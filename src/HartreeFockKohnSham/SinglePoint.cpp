#include <Eigen/Core>
#include <string>
#include <vector>
#include <Maniverse/Manifold/Manifold.h>
#include <Maniverse/Manifold/Flag.h>
#include <Maniverse/LinearSolver/ConjugateGradient.h>
#include <Maniverse/Optimizer/Newton.h>
#include <Maniverse/Optimizer/LBFGS.h>
#include <Maniverse/Optimizer/AugmentedLagrangian.h>
#include <Maniverse/Diagonalizer/Lanczos.h>

#include "ReadInput.h"
#include "SelfConsistentField.h"
#include "Objective.h"
#include "Constraint.h"
#include "DIIS.h"

namespace HartreeFockKohnSham{

static EigenMatrix Preconditioner(EigenMatrix U, EigenMatrix Uperp, EigenMatrix K, EigenMatrix L, EigenMatrix SV){
	EigenMatrix Omega = U.transpose() * SV;
	Omega = Omega.cwiseProduct(K);
	EigenMatrix Kappa = Uperp.transpose() * SV;
	Kappa = Kappa.cwiseProduct(L);
	return ( U * Omega + Uperp * Kappa ).eval();
}

} // namespace HartreeFockKohnSham

#define __R_Precon__(_P_, _K_, _L_){\
	if ( mwfn.Wfntype == 0 ) M._P_ = [scf = this, this_obj, bp = M.BlockParameters](Eigen::VectorXd V){\
		Eigen::VectorXd PV(V.size());\
		MV_Block(PV, 0, bp) = Preconditioner(\
			scf->couple(this_obj->Ccanos)[0],\
			this_obj->Ccano_virs[0],\
			this_obj->_K_[0], this_obj->_L_[0],\
			scf->int2c1e->Overlap * MV_constBlock(V, 0, bp)\
		);\
		return PV;\
	};\
}

#define __U_Precon__(_P_, _L_){\
	M._P_ = [scf = this, this_obj, bp = M.BlockParameters](Eigen::VectorXd V){\
		Eigen::VectorXd PV(V.size());\
		for ( int i = 0; i < 2; i++ ){\
			MV_Block(PV, i, bp) = Preconditioner(\
				Eigen::MatrixXd::Zero(bp[i][1], bp[i][2]), this_obj->Ccano_virs[i + 1],\
				Eigen::MatrixXd::Zero(bp[i][2], bp[i][2]), this_obj->_L_[i + 1],\
				scf->int2c1e->Overlap * MV_constBlock(V, i, bp)\
			);\
		}\
		return PV;\
	};\
}

#define __Make_Iterate__\
	std::vector<std::shared_ptr<Maniverse::Manifold>> flags;\
	std::vector<Maniverse::Function*> lower_ptrs;\
	if ( mwfn.Wfntype == 0 ){\
		Maniverse::Flag flag(Zs[0].leftCols(Norbs[0] + Norbs[1] + Norbs[2]), int2c1e->Overlap);\
		std::vector<int> space = {};\
		for ( int Norb : Norbs ) if ( Norb ) space.push_back(Norb);\
		flag.setBlockParameters(space);\
		flags = {flag.Share()};\
		std::vector<std::unique_ptr<Maniverse::Function>> lower_uptrs;\
		for ( std::vector<Eigen::MatrixXd>& lower : lowers ){\
			if ( twodettype == 0 ){\
				lower_uptrs.push_back(std::make_unique<Maniverse::Function>(Cons0(Norbs, int2c1e->Overlap, lower)));\
			}else{\
				lower_uptrs.push_back(std::make_unique<Maniverse::Function>(Cons12(Norbs[0], int2c1e->Overlap, lower)));\
			}\
		}\
		for ( std::unique_ptr<Maniverse::Function>& lower_uptr : lower_uptrs ) lower_ptrs.push_back(lower_uptr.get());\
	}else{\
		Maniverse::Flag flag1(Zs[0].leftCols(Norbs[1]), int2c1e->Overlap);\
		flag1.setBlockParameters({Norbs[1]});\
		Maniverse::Flag flag2(Zs[1].leftCols(Norbs[2]), int2c1e->Overlap);\
		flag2.setBlockParameters({Norbs[2]});\
		flags = {flag1.Share(), flag2.Share()};\
	}\
	Maniverse::Iterate M(*obj, flags, lower_ptrs);

void SCF::Calculate0(){
	using namespace HartreeFockKohnSham;
	Job::Calculate0();
	const std::string scftype = readSCF();
	if ( scftype == "DRY" ) return;

	const double nuc_nuc_energy = std::get<0>(mwfn.NuclearRepulsion());

	std::vector<Eigen::MatrixXd> Zs(mwfn.Orbitals.size());
	for ( int set = 0; set < (int)mwfn.Orbitals.size(); set++ ){
		Zs[set].resize(mwfn.getNumBasis(), mwfn.getNumBasis());
		Zs[set] <<
			mwfn.getCoefficientMatrix({.Set=set, .OccUpper=2, .OccLower=2}),
			mwfn.getCoefficientMatrix({.Set=set, .Type=1, .OccUpper=1, .OccLower=1}),
			mwfn.getCoefficientMatrix({.Set=set, .Type=2, .OccUpper=1, .OccLower=1}),
			mwfn.getCoefficientMatrix({.Set=set, .OccUpper=0, .OccLower=0})
		;
	}

	// SCF
	double scf_energy = 0;
	std::vector<Eigen::VectorXd> epss(Zs.size(), Eigen::VectorXd::Zero(mwfn.getNumBasis()));
	std::vector<Eigen::VectorXd> occs(Zs.size(), Eigen::VectorXd::Zero(mwfn.getNumBasis()));
	std::vector<Eigen::VectorXd> types(Zs.size(), Eigen::VectorXd::Zero(mwfn.getNumBasis()));
	if ( scftype == "DIIS" ){
		if ( mwfn.Wfntype == 0 && ( Norbs[1] != 0 || Norbs[2] != 0 || twodettype != 0 ) )
			throw std::runtime_error("DIIS is not implemented for restricted open-shell or two-determinant SCF!");
		auto [diis_energy, diis_epsilons, diis_orbitals] = DIIS_SCF(this, Zs, 1);
		scf_energy = diis_energy;
		epss = diis_epsilons;
		Zs = diis_orbitals;
		if ( mwfn.Wfntype == 0 ){
			occs[0].head(Norbs[0]).setConstant(2);
			occs[0].segment(Norbs[0], Norbs[1] + Norbs[2]).setConstant(1);
			occs[0].tail(mwfn.getNumBasis() - Norbs[0] - Norbs[1] - Norbs[2]).setConstant(0);
			types[0].head(Norbs[0]).setConstant(0);
			types[0].segment(Norbs[0], Norbs[1]).setConstant(1);
			types[0].segment(Norbs[0] + Norbs[1], Norbs[2]).setConstant(2);
			types[0].tail(mwfn.getNumBasis() - Norbs[0] - Norbs[1] - Norbs[2]).setConstant(0);
		}else{
			for ( int spin = 1; spin < 3; spin++ ){
				occs[spin - 1].head(Norbs[spin]).setConstant(1);
				occs[spin - 1].tail(mwfn.getNumBasis() - Norbs[spin]).setConstant(0);
				types[spin - 1].setConstant(spin);
			}
		}
	}else{
		std::unique_ptr<ObjBase> obj;
		if (scftype == "LBFGS")
			obj = std::make_unique<ObjLBFGS>(this);
		else if (scftype == "ARH")
			obj = std::make_unique<ObjARH>(this);
		else
			obj = std::make_unique<ObjNewton>(this);
		__Make_Iterate__
		const std::array<double, 3> tol = {1.e-8, 1.e-5, 1.e-5};
		const std::vector<double> cons_tol(lowers.size(), 1e-10);
		if ( scftype == "LBFGS" ){
			auto* this_obj = static_cast<ObjLBFGS*>(obj.get());
			if ( mwfn.Wfntype == 0 ){
				__R_Precon__(PreconditionerSqrt, Ksqrtinvs, Lsqrtinvs);
				__R_Precon__(PreconditionerInvSqrt, Ksqrts, Lsqrts);
			}else{
				__U_Precon__(PreconditionerSqrt, Lsqrtinvs);
				__U_Precon__(PreconditionerInvSqrt, Lsqrts);
			}
			if ( ! lower_ptrs.size() && ! Maniverse::LBFGS(
						M, tol,
						20, 300, 0.1, 0.75, 10, 1
			) ) throw std::runtime_error("Convergence failed!");
			if ( lower_ptrs.size() && ! Maniverse::AugmentedLagrangian(1, 3.3, 0.8, cons_tol, 100, 1)(Maniverse::LBFGS)(
						M, tol,
						20, 300, 0.1, 0.75, 10, 1
			) ) throw std::runtime_error("Convergence failed!");
		}else{
			auto* this_obj = static_cast<ObjNewtonBase*>(obj.get());
			if ( mwfn.Wfntype == 0 ){
				__R_Precon__(Preconditioner, Kinvs, Linvs);
			}else{
				__U_Precon__(Preconditioner, Linvs);
			};
			Maniverse::TrustRegion tr;
			const double ls_tol = scftype == "NEWTON" ? 0.001 : 0.01;
			Maniverse::ConjugateGradient cg(1, {ls_tol, ls_tol}, M.getDimension(), 1);
			Maniverse::initLinearSolverForNewton(cg, M);
			if ( ! lower_ptrs.size() && ! Maniverse::Newton(
						M, tr, cg, tol, 300, 1
			) ) throw std::runtime_error("Convergence failed!");
			if ( lower_ptrs.size() && ! Maniverse::AugmentedLagrangian(1, 3.3, 0.8, cons_tol, 100, 1)(Maniverse::Newton)(
						M, tr, cg, tol, 300, 1
			) ) throw std::runtime_error("Convergence failed!");
		}
		scf_energy = M.Objective->Value;
		if ( mwfn.Wfntype == 0 ){
			Zs[0] << couple(obj->Ccanos)[0], obj->Ccano_virs[0];
			epss[0] << couple(obj->epss)[0], obj->eps_virs[0];
			occs[0].head(Norbs[0]).setConstant(2);
			occs[0].segment(Norbs[0], Norbs[1] + Norbs[2]).setConstant(1);
			occs[0].tail( obj->nbasis - Norbs[0] - Norbs[1] - Norbs[2] ).setConstant(0);
			types[0].head(Norbs[0]).setConstant(0);
			types[0].segment(Norbs[0], Norbs[1]).setConstant(1);
			types[0].segment(Norbs[0] + Norbs[1], Norbs[2]).setConstant(2);
			types[0].tail( obj->nbasis - Norbs[0] - Norbs[1] - Norbs[2] ).setConstant(0);
		}else{
			for ( int spin = 1; spin < 3; spin++ ){
				Zs[spin - 1] << obj->Ccanos[spin], obj->Ccano_virs[spin];
				epss[spin - 1] << obj->epss[spin], obj->eps_virs[spin];
				occs[spin - 1].head(Norbs[spin]).setConstant(1);
				occs[spin - 1].tail( obj->nbasis - Norbs[spin] ).setConstant(0);
				types[spin - 1].setConstant(spin);
			}
		}
	}

	// Save results
	Energy = scf_energy + nuc_nuc_energy;
	for ( int set = 0; set < (int)Zs.size(); set++ ){
		mwfn.setCoefficientMatrix(Zs[set], {.Set = set});
		mwfn.setEnergy(epss[set], {.Set = set});
		mwfn.setOccupation(occs[set], {.Set = set});
		for ( int orb = 0; orb < mwfn.getNumBasis(); orb++ ){
			mwfn.Orbitals[set][orb].Type = types[set][orb];
		}
	}

	// Stability analysis
	const int stable = readStable();
	if ( stable == 0 ) return;
	auto obj = std::make_unique<ObjNewton>(this);
	__Make_Iterate__
	M.Calculate(M.getPoint(), {0, 1, 2});
	M.setGradient();
	if ( lower_ptrs.size() > 0 ) M.setLambda(M.calcLambda());
	const auto [Evals, Evecs] = Maniverse::Lanczos(M, stable, 0, lower_ptrs.size() > 0, 1);
	if ( Evals[0] > 0 ) return;
	std::printf("Non-positive curvature:\n");
	for ( int set = 0; set < (int)Zs.size(); set++ ){
		std::printf("Orbital set %d:\n", set);
		const Eigen::MatrixXd C = (
			mwfn.Wfntype == 0 ?
			Zs[set].leftCols(Norbs[0] + Norbs[1] + Norbs[2]) :
			Zs[set].leftCols(Norbs[set + 1])
		);
		const Eigen::MatrixXd Y = int2c1e->Overlap * C;
		const Eigen::Map<const Eigen::MatrixXd> X = MV_constBlock(Evecs[0], set, M.BlockParameters);
		Eigen::MatrixXd Omega =  X * Y.transpose() - Y * X.transpose() + Y * ( Y.transpose() * X ) * Y.transpose();
		for ( int i = 0; i < 3; i++ ){
			int maxRow, maxCol;
			Omega.cwiseAbs().maxCoeff(&maxRow, &maxCol);
			std::printf("%d <-> %d  % f\n", maxCol, maxRow, Omega(maxRow, maxCol));
			Omega(maxRow, maxCol) = Omega(maxCol, maxRow) = 0;
		}
	}
}

void SCF::PostProcess0(){
	Job::PostProcess0();
	mwfn.PrintOrbitals();
	std::printf("Exporting wavefunction information to %s ...\n", mwfnName.c_str());
	mwfn.Export(mwfnName);
}