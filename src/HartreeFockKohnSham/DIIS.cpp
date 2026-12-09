#include <Eigen/Dense>
#include <cassert>
#include <functional>
#include <stdexcept>

#include "../main.h"
#include "../DIIS/AEDIIS.h"
#include "../DIIS/CDIIS.h"

#include "DIIS.h"
#include "SelfConsistentField.h"

std::tuple<double, std::vector<Eigen::VectorXd>, std::vector<Eigen::MatrixXd>> RunSCFDIIS(
		SCF* scf,
		const std::vector<Eigen::MatrixXd>& initial_orbitals,
		int output){
	const int nbasis = scf->int2c1e->Overlap.rows();
	const bool restricted = scf->mwfn.Wfntype == 0;
	const int nsets = restricted ? 1 : 2;
	const Eigen::MatrixXd& S = scf->int2c1e->Overlap;
	const Eigen::MatrixXd Hcore = scf->int2c1e->Kinetic + scf->int2c1e->Nuclear;

	Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> overlap_solver(S);
	const Eigen::MatrixXd sinvsqrt = overlap_solver.operatorInverseSqrt();

	double oldE = 0;
	double E = 0;
	std::vector<Eigen::VectorXd> epsilons(nsets);
	std::vector<Eigen::MatrixXd> orbitals(nsets);

	std::function<std::tuple<
			std::vector<Eigen::MatrixXd>,
			std::vector<Eigen::MatrixXd>,
			std::vector<Eigen::MatrixXd>
			>(std::vector<Eigen::MatrixXd>&, std::vector<bool>&)
	> update_func;

	update_func = [&](std::vector<Eigen::MatrixXd>& Fs_, std::vector<bool>&){
		assert(Fs_.size() == 1 && "SCF DIIS co-optimizes one packed Fock matrix.");
		Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigensolver;
		std::vector<Eigen::MatrixXd> Ds(3, Eigen::MatrixXd::Zero(0, 0));
		Eigen::MatrixXd Fnew(nbasis, nsets * nbasis);
		Eigen::MatrixXd residual(nbasis, nsets * nbasis);
		Eigen::MatrixXd auxiliary(nbasis, nsets * nbasis + 1);

		for ( int iset = 0; iset < nsets; iset++ ){
			const int set = restricted ? 0 : iset + 1;
			const Eigen::MatrixXd Z = initial_orbitals[iset];
			const Eigen::MatrixXd F = Fs_[0].middleCols(iset * nbasis, nbasis);
			eigensolver.compute(Z.transpose() * F * Z);
			epsilons[iset] = eigensolver.eigenvalues();
			orbitals[iset] = Z * eigensolver.eigenvectors();
			const Eigen::MatrixXd Cocc = orbitals[iset].leftCols(scf->Norbs[set]);
			Ds[set] = Cocc * Cocc.transpose();
		}

		oldE = E;
		const auto [J, Kd, Ka, Kb] = scf->int4c2e->ContractInts(
			Ds[0], Ds[1], Ds[2], nthreads, 1
		);

		E = 0;
		if ( restricted ){
			const Eigen::MatrixXd Fhf = Hcore + J - Kd;
			Fnew << Fhf;
			E += Ds[0].cwiseProduct(Hcore + Fhf).sum();
		}else{
			const Eigen::MatrixXd Fhfa = Hcore + J - Ka;
			const Eigen::MatrixXd Fhfb = Hcore + J - Kb;
			Fnew << Fhfa, Fhfb;
			E += 0.5 * (
				Ds[1].cwiseProduct(Hcore + Fhfa).sum()
				+ Ds[2].cwiseProduct(Hcore + Fhfb).sum()
			);
		}

		if ( scf->xc ){
			if ( restricted ) scf->grid.getDensity({2 * Ds[0]});
			else scf->grid.getDensity({Ds[1], Ds[2]});
			scf->xc.Evaluate("ev", scf->grid);
			const std::vector<Eigen::MatrixXd> Gxcs = scf->grid.getFock();
			for ( int iset = 0; iset < nsets; iset++ )
				Fnew.middleCols(iset * nbasis, nbasis) += Gxcs[iset];
			E += scf->grid.getEnergy();
		}

		for ( int iset = 0; iset < nsets; iset++ ){
			const int set = restricted ? 0 : iset + 1;
			const Eigen::MatrixXd& D = Ds[set];
			const Eigen::MatrixXd Fset = Fnew.middleCols(iset * nbasis, nbasis);
			Eigen::MatrixXd commutator = Fset * D * S - S * D * Fset;
			if ( restricted ) residual.middleCols(iset * nbasis, nbasis) = 2 * commutator;
			else residual.middleCols(iset * nbasis, nbasis) = sinvsqrt * commutator * sinvsqrt;
			auxiliary.middleCols(iset * nbasis, nbasis) = D;
		}
		auxiliary(0, nsets * nbasis) = E;

		if ( output > 0 ){
			std::printf("Electronic energy = %.10f\n", E);
			std::printf("Changed by %E from the last step\n", E - oldE);
		}

		return std::make_tuple(
			std::vector<Eigen::MatrixXd>{Fnew},
			std::vector<Eigen::MatrixXd>{residual},
			std::vector<Eigen::MatrixXd>{auxiliary}
		);
	};

	Eigen::MatrixXd packed_initial(nbasis, nsets * nbasis);
	for ( int iset = 0; iset < nsets; iset++ ){
		const int set = restricted ? 0 : iset;
		packed_initial.middleCols(iset * nbasis, nbasis) =
			scf->mwfn.getFock({.Set = set});
	}
	std::vector<Eigen::MatrixXd> Fs = {packed_initial};

	ADIIS adiis(&update_func, 1, 20, 1e-1, 300, output > 0 ? 2 : 0);
	if ( !adiis.Run(Fs) ) throw std::runtime_error("ADIIS convergence failed!");
	CDIIS cdiis(&update_func, 1, 20, 1e-6, 300, output > 0 ? 2 : 0);
	cdiis.Steal(adiis);
	if ( !cdiis.Run(Fs) ) throw std::runtime_error("CDIIS convergence failed!");

	return std::make_tuple(E, epsilons, orbitals);
}
