#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <vector>
#include <Maniverse/Manifold/Manifold.h>

#include "../Macro.h"
#include "../main.h"

#include "GrandCanonical.h"
#include "Objective.h"

namespace GrandCanonical{

static std::function<double (double)> SafeInverse = [](double x){
	return x == 0 ? 0 : 1. / x;
};

ObjBase::ObjBase(GCSCF* gcscf, int output): gcscf(gcscf), output(output){
	Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(gcscf->int2c1e->Overlap);
	Ssqrt = es.operatorSqrt();
	Ssqrtinv = es.operatorInverseSqrt();
	Hcore = gcscf->int2c1e->Kinetic + gcscf->int2c1e->Nuclear;
	nbasis = Ssqrt.rows();
}

#define Occ_a_arr Occ_a.array()
#define Occ_oa_arr Occ_oa.array()
void ObjBase::Calculate(std::vector<Eigen::MatrixXd> X, std::vector<int> derivatives){
	if ( std::count(derivatives.begin(), derivatives.end(), 0) ){
		C_oa = X[0];
		Occ_a = X.size() == 2 ? Eigen::VectorXd(X[1].col(0)) : Eigen::VectorXd::Zero(0);
		Na = Occ_a.size();
		No = C_oa.cols() - Na;
		Nv = nbasis - No - Na;
		C_a = C_oa.rightCols(Na);
		Eigen::HouseholderQR<Eigen::MatrixXd> qr(Ssqrt * C_oa);
		C_v = Ssqrtinv * Eigen::MatrixXd(qr.householderQ()).rightCols(Nv);
		Occ_oa = Eigen::VectorXd::Ones(No + Na);
		Occ_oa.tail(Na) = Occ_a;

		if ( output > 0 ){
			std::printf("Fractional occupation:");
			for ( int i = 0; i < Na; i++ ) std::printf(" %f", Occ_a(i));
			std::printf("\n");
		}
		for ( int i = 0; i < Na; i++ ) if ( Occ_a(i) > 1. - Eta ) throw OneMoreOccupied();
		for ( int i = 0; i < Na; i++ ) if ( Occ_a(i) < Eta ) throw OneMoreVirtual();
		if ( output > 0 ) std::printf("Total number of electrons = %.10f\n", 2 * Occ_oa.sum());

		D = C_oa * Occ_oa.asDiagonal() * C_oa.transpose();
		const auto [J, K, _, __] = gcscf->int4c2e->ContractInts(
			D, Eigen::MatrixXd::Zero(0, 0), Eigen::MatrixXd::Zero(0, 0), nthreads, 1
		);
		const Eigen::MatrixXd Fhf = Hcore + J - K;
		double Exc = 0;
		Eigen::MatrixXd Gxc = Eigen::MatrixXd::Zero(nbasis, nbasis);
		if ( gcscf->xc ){
			gcscf->grid.getDensity({ 2 * D });
			gcscf->xc.Evaluate("ev", gcscf->grid);
			Exc = gcscf->grid.getEnergy();
			Gxc = gcscf->grid.getFock()[0];
		}
		F = Fhf + Gxc;
		Value = D.cwiseProduct(Hcore + Fhf).sum() + Exc
			+ 2 * gcscf->Temperature * (
				Occ_a_arr.pow(Occ_a_arr).log() +
				( 1. - Occ_a_arr ).pow( 1. - Occ_a_arr ).log()
			).sum()
			- 2 * gcscf->ChemicalPotential * Occ_oa_arr.sum();
	}

	if ( std::count(derivatives.begin(), derivatives.end(), 1) ){
		const Eigen::MatrixXd GradC = 4 * F * C_oa * Occ_oa.asDiagonal();
		Gradient = { GradC };
		if ( Na ){
			const Eigen::VectorXd GradOcc1 = ( C_oa.transpose() * F * C_oa ).diagonal().tail(Na) * 2;
			const Eigen::VectorXd GradOcc2 = - 2 * ( gcscf->Temperature * ( 1. / Occ_a_arr - 1. ).log() + gcscf->ChemicalPotential ).matrix();
			Gradient.push_back( GradOcc1 + GradOcc2 );
		}

		Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> generalized_eigensolver(F, gcscf->int2c1e->Overlap);
		Eps_oav = generalized_eigensolver.eigenvalues();

		Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigensolver;
		C_oa_cano = C_oa;
		Eps_cano.resize(nbasis);
		if ( No ){
			const Eigen::MatrixXd Focc = C_oa.leftCols(No).transpose() * F * C_oa.leftCols(No);
			eigensolver.compute(Focc);
			C_oa_cano.leftCols(No) = C_oa.leftCols(No) * eigensolver.eigenvectors();
			Eps_cano.head(No) = eigensolver.eigenvalues();
		}
		if ( Na ){
			Eps_cano.segment(No, Na) = ( C_a.transpose() * F * C_a ).diagonal();
		}
		if ( Nv ){
			const Eigen::MatrixXd Fvir = C_v.transpose() * F * C_v;
			eigensolver.compute(Fvir);
			C_v = C_v * eigensolver.eigenvectors();
			Eps_cano.tail(Nv) = eigensolver.eigenvalues();
		}

		// Preconditioner
		// https://doi.org/10.1016/j.cpc.2016.06.023
		Eigen::MatrixXd A = Eigen::MatrixXd::Zero(nbasis, nbasis);
		for ( int i = 0; i < nbasis; i++ ){
			const double occ_i = i < No + Na ? Occ_oa(i) : 0;
			for ( int j = i; j < nbasis; j++ ){
				const double occ_j = j < No + Na ? Occ_oa(j) : 0;
				const double occ_diff = occ_i - occ_j;
				if ( std::abs(occ_diff) > Eta ) A(i, j) = A(j, i) = - 2 * ( Eps_cano(i) - Eps_cano(j) ) * occ_diff;
			}
		}
		this->K = A.topLeftCorner(No + Na, No + Na);
		this->L = A.bottomLeftCorner(Nv, No + Na);
	}
}

void ObjLBFGS::Calculate(std::vector<Eigen::MatrixXd> X, std::vector<int> derivatives){
	ObjBase::Calculate(X, derivatives);
	if ( std::count(derivatives.begin(), derivatives.end(), 1) ){
		Ksqrt = K.cwiseSqrt();
		Ksqrtinv = Ksqrt.unaryExpr(SafeInverse);
		Lsqrt = L.cwiseSqrt();
		Lsqrtinv = Lsqrt.unaryExpr(SafeInverse);
	}
}

void ObjNewtonBase::Calculate(std::vector<Eigen::MatrixXd> X, std::vector<int> derivatives){
	ObjBase::Calculate(X, derivatives);
	if ( std::count(derivatives.begin(), derivatives.end(), 1) ){
		Kinv = K.unaryExpr(SafeInverse);
		Linv = L.unaryExpr(SafeInverse);
	}
}

std::vector<Eigen::MatrixXd> ObjNewtonBase::Hessian(std::vector<Eigen::MatrixXd> dX) const{
	const Eigen::MatrixXd& dC_oa = dX[0];

	// HCC
	Eigen::MatrixXd dD = C_oa * Occ_oa.asDiagonal() * dC_oa.transpose();
	dD += dD.transpose().eval();
	const Eigen::MatrixXd FoverC = DensityHessian(dD);
	const Eigen::MatrixXd HCC = 4 * (
		FoverC * C_oa +
		F * dC_oa
	) * Occ_oa.asDiagonal();
	if ( Na == 0 ) return std::vector<Eigen::MatrixXd>{ HCC };
	else{
		const Eigen::VectorXd dN_a = dX[1].col(0);

		// HCN
		const Eigen::MatrixXd dD_a = C_a * dN_a.asDiagonal() * C_a.transpose();
		const Eigen::MatrixXd FoverN = DensityHessian(dD_a);
		Eigen::MatrixXd HCN = FoverN * C_oa * Occ_oa.asDiagonal();
		HCN.rightCols(Na) += F * C_a * dN_a.asDiagonal();
		HCN *= 4;

		// HNC
		const Eigen::VectorXd HNC = 2 * (
			2 * dC_oa.rightCols(Na).transpose() * F * C_a
			+ C_a.transpose() * FoverC * C_a
		).diagonal();

		// HNN
		const Eigen::VectorXd HNN = 2 * (
			( C_a.transpose() * FoverN * C_a ).diagonal()
			- ( gcscf->Temperature / Occ_a_arr / ( Occ_a_arr - 1. ) ).matrix().cwiseProduct(dN_a)
		);

		return std::vector<Eigen::MatrixXd>{
			HCC + HCN,
			HNC + HNN
		};
	}
}

void ObjNewton::Calculate(std::vector<Eigen::MatrixXd> X, std::vector<int> derivatives){
	ObjNewtonBase::Calculate(X, derivatives);
	if ( std::count(derivatives.begin(), derivatives.end(), 2) && gcscf->xc ){
		gcscf->xc.Evaluate("f", gcscf->grid);
	}
}

Eigen::MatrixXd ObjNewton::DensityHessian(Eigen::MatrixXd dD) const{
	const auto [J, K, _, __] = gcscf->int4c2e->ContractInts(
		dD, Eigen::MatrixXd::Zero(0, 0), Eigen::MatrixXd::Zero(0, 0), nthreads, 0
	);
	const Eigen::MatrixXd FhfU = J - K;
	Eigen::MatrixXd FxcU = Eigen::MatrixXd::Zero(nbasis, nbasis);
	if ( gcscf->xc ){
		gcscf->grid.getDensityU({{ 2 * dD }});
		FxcU = gcscf->grid.template getFockU<u_t>()[0][0];
	}
	return FhfU + FxcU;
}

void ObjARH::Calculate(std::vector<Eigen::MatrixXd> X, std::vector<int> derivatives){
	ObjNewtonBase::Calculate(X, derivatives);
	if ( std::count(derivatives.begin(), derivatives.end(), 1) ){
		arh.Append(Ssqrt * D * Ssqrt, Ssqrtinv * F * Ssqrtinv);
	}
}

Eigen::MatrixXd ObjARH::DensityHessian(Eigen::MatrixXd dD) const{
	const Eigen::MatrixXd dD_orthogonal = Ssqrt * dD * Ssqrt;
	return Ssqrt * arh.Hessian(dD_orthogonal) * Ssqrt;
}

} // namespace GrandCanonical
