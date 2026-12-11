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

	if ( mwfn.Wfntype != 0 )
		throw std::runtime_error("Grand-canonical SCF only supports spin-restricted wavefunctions!");

	const double nuc_nuc_energy = std::get<0>(mwfn.NuclearRepulsion());

	const std::string scftype = readSCF();
	if ( scftype == "DRY" ) return;
	if ( scftype == "DIIS" )
		throw std::runtime_error("DIIS for GCSCF is not implemented yet!");

	Eigen::MatrixXd C = mwfn.getCoefficientMatrix({.Set = 0});
	Eigen::VectorXd all_occ = mwfn.getOccupation({.Set = 0}) / 2.;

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

	// Save results
	Energy = obj->Value + nuc_nuc_energy;
	mwfn.setCoefficientMatrix(C, {.Set = 0});
	mwfn.setEnergy(obj->Eps_cano, {.Set = 0});
	mwfn.setOccupation(2 * all_occ, {.Set = 0});
	for ( int orb = 0; orb < mwfn.getNumBasis(); orb++ ){
		mwfn.Orbitals[0][orb].Type = 0;
	}
}
