#include <Eigen/Dense>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "../main.h"
#include "../DIIS/AEDIIS.h"
#include "../DIIS/CDIIS.h"

#include "DIIS.h"
#include "GrandCanonical.h"

std::tuple<
	double,
	std::vector<Eigen::VectorXd>,
	std::vector<Eigen::VectorXd>,
	std::vector<Eigen::MatrixXd>
> DIIS_GCSCF(
		GCSCF* gcscf,
		const std::vector<Eigen::VectorXd>& initial_occupations,
		const std::vector<Eigen::MatrixXd>& initial_orbitals,
		int output){
	const int nbasis = gcscf->overlap.getMat().rows();
	const bool restricted = gcscf->mwfn.Wfntype == 0;
	const int nsets = restricted ? 1 : 2;
	const double spin_occ = restricted ? 2. : 1.;
	const double T = gcscf->Temperature;
	const double Mu = gcscf->ChemicalPotential;
	const Eigen::MatrixXd& S = gcscf->overlap.getMat();
	const Eigen::MatrixXd Hcore = gcscf->kinetic.getMat() + gcscf->nuclear.getMat();

	Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> overlap_solver(S);
	const Eigen::MatrixXd sinvsqrt = overlap_solver.operatorInverseSqrt();

	double oldE = 0;
	double E = 0;
	std::vector<Eigen::VectorXd> epsilons(nsets, Eigen::VectorXd::Zero(nbasis));
	std::vector<Eigen::VectorXd> occupations = initial_occupations;
	std::vector<Eigen::MatrixXd> orbitals(nsets, Eigen::MatrixXd::Zero(nbasis, nbasis));
	bool first_iter = true;

	std::function<std::tuple<
			std::vector<Eigen::MatrixXd>,
			std::vector<Eigen::MatrixXd>,
			std::vector<Eigen::MatrixXd>
			>(std::vector<Eigen::MatrixXd>&, std::vector<bool>&)
	> update_func;

	update_func = [&](std::vector<Eigen::MatrixXd>& Fs_, std::vector<bool>&){
		assert(Fs_.size() == 1 && "GCSCF DIIS co-optimizes one packed Fock matrix.");
		Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigensolver;
		std::vector<Eigen::MatrixXd> Ds(3, Eigen::MatrixXd::Zero(0, 0));
		Eigen::MatrixXd Fnew(nbasis, nsets * nbasis);
		Eigen::MatrixXd residual(nbasis, nsets * nbasis);
		Eigen::MatrixXd auxiliary(nbasis, nsets * nbasis + 1);

		oldE = E;
		E = 0;
		double nelec = 0;
		for ( int iset = 0; iset < nsets; iset++ ){
			const int set = restricted ? 0 : iset + 1;
			const Eigen::MatrixXd& Z = initial_orbitals[iset];
			const Eigen::MatrixXd F = Fs_[0].middleCols(iset * nbasis, nbasis);
			eigensolver.compute(Z.transpose() * F * Z);
			epsilons[iset] = eigensolver.eigenvalues();
			orbitals[iset] = Z * eigensolver.eigenvectors();
			if ( !first_iter && T > 0 ){
				occupations[iset] = (
					1. / ( 1. + ( ( epsilons[iset].array() - Mu ) / T ).exp() )
				).matrix();
			}
			const Eigen::ArrayXd ns = occupations[iset].array();
			nelec += spin_occ * ns.sum();
			if ( T > 0 ){
				E += spin_occ * T * (
					ns.pow(ns).log() + ( 1. - ns ).pow( 1. - ns ).log()
				).sum();
			}
			E -= spin_occ * Mu * ns.sum();
			Ds[set] = orbitals[iset] * occupations[iset].asDiagonal() * orbitals[iset].transpose();
		}
		first_iter = false;
		if ( output > 0 ) std::printf("Total number of electrons = %.10f\n", nelec);

		const auto [J, Kd, Ka, Kb] = gcscf->int4c2e->ContractInts(
			Ds[0], Ds[1], Ds[2], nthreads, 1
		);
		const std::array<const Eigen::MatrixXd*, 3> Ks = { &Kd, &Ka, &Kb };
		for ( int iset = 0; iset < nsets; iset++ ){
			const int set = restricted ? 0 : iset + 1;
			const Eigen::MatrixXd Fhf = Hcore + J - *Ks[set];
			Fnew.middleCols(iset * nbasis, nbasis) = Fhf;
			E += 0.5 * spin_occ * Ds[set].cwiseProduct(Hcore + Fhf).sum();
		}

		if ( gcscf->xc ){
			std::vector<Eigen::MatrixXd> Dab;
			for ( int iset = 0; iset < nsets; iset++ ){
				const int set = restricted ? 0 : iset + 1;
				Dab.push_back(spin_occ * Ds[set]);
			}
			gcscf->grid.getDensity(Dab);
			gcscf->xc.Evaluate("ev", gcscf->grid);
			const std::vector<Eigen::MatrixXd> Gxcs = gcscf->grid.getFock();
			for ( int iset = 0; iset < nsets; iset++ )
				Fnew.middleCols(iset * nbasis, nbasis) += Gxcs[iset];
			E += gcscf->grid.getEnergy();
		}

		for ( int iset = 0; iset < nsets; iset++ ){
			const int set = restricted ? 0 : iset + 1;
			const Eigen::MatrixXd& D = Ds[set];
			const Eigen::MatrixXd Fset = Fnew.middleCols(iset * nbasis, nbasis);
			const Eigen::MatrixXd commutator = Fset * D * S - S * D * Fset;
			residual.middleCols(iset * nbasis, nbasis) = sinvsqrt * commutator * sinvsqrt;
			auxiliary.middleCols(iset * nbasis, nbasis) = D;
		}
		auxiliary(0, nsets * nbasis) = E;

		if ( output > 0 ){
			if ( T == 0 ) std::printf("Electronic energy = %.10f\n", E);
			else std::printf("Electronic grand potential = %.10f\n", E);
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
		packed_initial.middleCols(iset * nbasis, nbasis) =
			gcscf->mwfn.getFock({.Set = iset});
	}
	std::vector<Eigen::MatrixXd> Fs = {packed_initial};

	ADIIS adiis(&update_func, 1, 20, 1e-1, 300, output > 0 ? 2 : 0);
	if ( T == 0 && !adiis.Run(Fs) ) throw std::runtime_error("ADIIS convergence failed!");
	CDIIS cdiis(&update_func, 1, 20, 1e-6, 300, output > 0 ? 2 : 0);
	if ( T > 0 ) cdiis.Damps.push_back(std::make_tuple(0.1, 100, 0.75));
	cdiis.Steal(adiis);
	if ( !cdiis.Run(Fs) ) throw std::runtime_error("CDIIS convergence failed!");

	return std::make_tuple(E, epsilons, occupations, orbitals);
}
