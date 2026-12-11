#include <Eigen/Dense>
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
#include <Maniverse/Manifold/Manifold.h>
#include <Maniverse/Manifold/Flag.h>
#include <Maniverse/Manifold/Euclidean.h>
#include <Maniverse/LinearSolver/ConjugateGradient.h>
#include <Maniverse/Optimizer/Newton.h>
#include <Maniverse/Optimizer/LBFGS.h>

#include "../HartreeFockKohnSham/ReadInput.h"
#include "../HartreeFockKohnSham/AugmentedRoothaanHall.h"
#include "GrandCanonical.h"
#include "Objective.h"
#include "DIIS.h"

namespace GrandCanonical{

static Eigen::MatrixXd Preconditioner(
		Eigen::MatrixXd U, Eigen::MatrixXd Uperp,
		Eigen::MatrixXd K, Eigen::MatrixXd L,
		Eigen::MatrixXd SV){
	Eigen::MatrixXd Omega = U.transpose() * SV;
	Omega = Omega.cwiseProduct(K);
	Eigen::MatrixXd Kappa = Uperp.transpose() * SV;
	Kappa = Kappa.cwiseProduct(L);
	return ( U * Omega + Uperp * Kappa ).eval();
}

static Eigen::VectorXd FermiDirac(Eigen::VectorXd epsilons, double T, double Mu, int order){
	Eigen::ArrayXd ns = 1. / ( 1. + ( ( epsilons.array() - Mu ) / T ).exp() );
	Eigen::ArrayXd res = ns / std::pow( - T, order );
	for ( int i = 1; i <= order; i++ ) res *= 1. - i * ns;
	return res.matrix();
}

static std::tuple<int, int, int> Regularize(Eigen::VectorXd& occ, double threshold){
	int ni = 0;
	int na = 0;
	int nv = 0;
	for ( int i = 0; i < occ.size(); i++ ){
		if ( occ(i) > 1. - threshold ){
			ni++;
			occ(i) = 1;
		}else if ( occ(i) > threshold ) na++;
		else{
			nv++;
			occ(i) = 0;
		}
	}
	return std::make_tuple(ni, na, nv);
}

} // namespace GrandCanonical

#define __GC_Precon__(_P_, _K_, _L_){\
	M._P_ = [gcscf = this, this_obj, bp = M.BlockParameters](Eigen::VectorXd V){\
		Eigen::VectorXd PV(V.size());\
		MV_Block(PV, 0, bp) = Preconditioner(\
			this_obj->C_oa_cano, this_obj->C_v, this_obj->_K_, this_obj->_L_,\
			gcscf->int2c1e->Overlap * MV_constBlock(V, 0, bp)\
		);\
		if ( bp.size() > 1 ) MV_Block(PV, 1, bp) = MV_constBlock(V, 1, bp);\
		return PV;\
	};\
}

void GCSCF::Calculate0(){
	using namespace GrandCanonical;
	Job::Calculate0();

	const double nuc_nuc_energy = std::get<0>(mwfn.NuclearRepulsion());

	const std::string scftype = readSCF();
	if ( scftype == "DRY" ) return;

	const bool restricted = mwfn.Wfntype == 0;
	const int nsets = restricted ? 1 : 2;
	const double spin_occ = restricted ? 2. : 1.;

	double scf_energy = 0;
	std::vector<Eigen::MatrixXd> Zs(nsets);
	std::vector<Eigen::VectorXd> epss(nsets);
	std::vector<Eigen::VectorXd> occs(nsets);
	for ( int set = 0; set < nsets; set++ ){
		Zs[set] = mwfn.getCoefficientMatrix({.Set = set});
		occs[set] = mwfn.getOccupation({.Set = set}) / spin_occ;
	}

	if ( scftype == "DIIS" ){
		auto [diis_energy, diis_epsilons, diis_occupations, diis_orbitals] = DIIS_GCSCF(this, occs, Zs, 1);
		scf_energy = diis_energy;
		epss = diis_epsilons;
		occs = diis_occupations;
		Zs = diis_orbitals;
	}else{
		if ( !restricted )
			throw std::runtime_error("Riemannian optimization for unrestricted GCSCF is not implemented yet!");

		Eigen::MatrixXd& C = Zs[0];
		Eigen::VectorXd& all_occ = occs[0];

		const int output = 1;
		int No, Na, Nv;
		std::array<double, 3> tol = {1.e-3, 1.e-2, 1.e-2};
		AugmentedRoothaanHall arh(20, 1);
		std::unique_ptr<ObjBase> obj;

		RESTART:
		std::tie(No, Na, Nv) = Regularize(all_occ, Eta);
		Maniverse::Flag flag(C.leftCols(No + Na), int2c1e->Overlap);
		std::vector<int> spaces;
		if ( No > 0 ) spaces.push_back(No);
		for ( int i = 0; i < Na; i++ ) spaces.push_back(1);
		flag.setBlockParameters(spaces);
		std::vector<std::shared_ptr<Maniverse::Manifold>> ms = {flag.Share()};
		if ( Na > 0 ){
			Maniverse::Euclidean euclidean(all_occ(Eigen::seqN(No, Na)));
			ms.push_back(euclidean.Share());
		}
		if ( scftype == "LBFGS" ){
			obj = std::make_unique<ObjLBFGS>(this, output);
		}else if ( scftype == "ARH" ){
			auto obj_arh = std::make_unique<ObjARH>(this, output);
			obj_arh->arh = arh;
			obj = std::move(obj_arh);
		}else{
			obj = std::make_unique<ObjNewton>(this, output);
		}
		Maniverse::Iterate M(*obj, ms);

		try{
			if ( scftype == "LBFGS" ){
				auto* this_obj = static_cast<ObjLBFGS*>(obj.get());
				__GC_Precon__(PreconditionerSqrt, Ksqrtinv, Lsqrtinv);
				__GC_Precon__(PreconditionerInvSqrt, Ksqrt, Lsqrt);
				if ( ! Maniverse::LBFGS(
							M, tol,
							20, 300, 0.1, 0.75, 10, output
				) ) throw std::runtime_error("Convergence failed!");
			}else{
				auto* this_obj = static_cast<ObjNewtonBase*>(obj.get());
				__GC_Precon__(Preconditioner, Kinv, Linv);
				Maniverse::TrustRegion tr;
				const double ls_tol = scftype == "NEWTON" ? 0.001 : 0.01;
				Maniverse::ConjugateGradient cg(1, {ls_tol, ls_tol}, M.getDimension(), 1);
				Maniverse::initLinearSolverForNewton(cg, M);
				if ( ! Maniverse::Newton(
							M, tr, cg, tol, 300, output
				) ) throw std::runtime_error("Convergence failed!");
				if ( scftype == "ARH" ) arh = static_cast<ObjARH*>(obj.get())->arh;
			}
		}catch (OneMoreOccupied&){
			if ( output ) std::printf("One active orbital is set to occupied!\n");
			C << obj->C_oa, obj->C_v;
			all_occ = Eigen::VectorXd::Zero(C.cols());
			all_occ.head(No + Na) = obj->Occ_oa;
			all_occ(No) = 1;
			No++;
			Na--;
			goto RESTART;
		}catch (OneMoreVirtual&){
			if ( output ) std::printf("One active orbital is set to virtual!\n");
			C << obj->C_oa, obj->C_v;
			all_occ = Eigen::VectorXd::Zero(C.cols());
			all_occ.head(No + Na) = obj->Occ_oa;
			all_occ(No + Na) = 0;
			Na--;
			Nv++;
			goto RESTART;
		}
		C << obj->C_oa_cano, obj->C_v;
		all_occ = Eigen::VectorXd::Zero(C.cols());
		all_occ.head(No + Na) = obj->Occ_oa;
		Eigen::VectorXd all_occ_new = FermiDirac(obj->Eps_oav, Temperature, ChemicalPotential, 0);
		auto [No_new, Na_new, Nv_new] = Regularize(all_occ_new, Eta);
		if ( No != No_new || Na != Na_new || Nv != Nv_new ){
			Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigensolver;
			if ( No > No_new ){
				const Eigen::MatrixXd Co = C.leftCols(No);
				const Eigen::MatrixXd Fo = Co.transpose() * obj->F * Co;
				eigensolver.compute(Fo);
				C.leftCols(No) = Co * eigensolver.eigenvectors();
				all_occ(No - 1) = 1. - Eta2;
				No--;
			}
			if ( Nv > Nv_new ){
				const Eigen::MatrixXd Cv = C.rightCols(Nv);
				const Eigen::MatrixXd Fv = Cv.transpose() * obj->F * Cv;
				eigensolver.compute(Fv);
				C.rightCols(Nv) = Cv * eigensolver.eigenvectors();
				all_occ(C.rows() - Nv) = Eta2;
				Nv--;
			}
			Na = C.rows() - No - Nv;
			if ( output ) std::printf("Switching manifold due to inconsistent orbital energy and occupation!\n");
			goto RESTART;
		}
		if ( tol != std::array<double, 3>{1e-8, 1e-5, 1e-5} ){
			if ( output ) std::printf("Switching to higher convergence precision!\n");
			tol = {1e-8, 1e-5, 1e-5};
			if ( scftype == "ARH" ){
				arh.Ps.pop_back();
				arh.Gs.pop_back();
			}
			goto RESTART;
		}

		scf_energy = obj->Value;
		epss[0] = obj->Eps_cano;
	}

	// Save results
	Energy = scf_energy + nuc_nuc_energy;
	for ( int set = 0; set < nsets; set++ ){
		mwfn.setCoefficientMatrix(Zs[set], {.Set = set});
		mwfn.setEnergy(epss[set], {.Set = set});
		mwfn.setOccupation(spin_occ * occs[set], {.Set = set});
		for ( int orb = 0; orb < mwfn.getNumBasis(); orb++ ){
			mwfn.Orbitals[set][orb].Type = restricted ? 0 : set + 1;
		}
	}
}
