#include <Eigen/Core>
#include <vector>
#include <array>
#include <Maniverse/Manifold/Manifold.h>

#include "Constraint.h"

namespace HartreeFockKohnSham{

ObjDeterminant::ObjDeterminant(Eigen::MatrixXd C0) : C0(C0){
	C.resize(C0.rows(), C0.cols());
	C0tC.resize(C0.cols(), C0.cols());
	C0tCinv.resize(C0.cols(), C0.cols());
	u0v0t.resize(C0.rows(), C0.rows());
	U0.resize(C0.rows(), 2);
	V0.resize(C0.rows(), 2);
}

void ObjDeterminant::Calculate(std::vector<Eigen::MatrixXd> C_, std::vector<int> derivatives){
	C = C_[0];
	if ( std::count(derivatives.begin(), derivatives.end(), 0) ){
		C0tC = C0.transpose() * C;
		Value = Eigen::HouseholderQR<Eigen::MatrixXd>(C0tC).determinant();
		if ( derivatives.size() == 1 ) return;
	}
	Eigen::BDCSVD<Eigen::MatrixXd, Eigen::ComputeFullU | Eigen::ComputeFullV> svd(C0tC);
	rank = 0;
	Eigen::VectorXd S = svd.singularValues();
	for ( double s : S ) if ( s > 1e-10 ) rank++;
	S = S.head(rank).eval();
	C0tCinv = svd.matrixV().leftCols(rank) * S.cwiseInverse().asDiagonal() * svd.matrixU().leftCols(rank).transpose();
	Gradient = { Eigen::MatrixXd::Zero(C0.rows(), C0.cols()) };
	if ( rank == C0.cols() ) Gradient = { Value * C0 * C0tCinv.transpose() };
	else{
		const double sing_prod = S.prod();
		const double detUV = Eigen::HouseholderQR<Eigen::MatrixXd>( svd.matrixU() * svd.matrixV() ).determinant();
		beta = sing_prod * detUV;
		if ( rank == C0.cols() - 1 ){
			u0 = svd.matrixU().col(rank);
			v0 = svd.matrixV().col(rank);
			u0v0t = u0 * v0.transpose();
			Gradient = { beta * C0 * u0v0t };
		}else if ( rank == C0.cols() - 2 ){
			U0 = svd.matrixU().rightCols(2);
			V0 = svd.matrixV().rightCols(2);
		}
	}
}

std::vector<Eigen::MatrixXd> ObjDeterminant::Hessian(std::vector<Eigen::MatrixXd> X_) const{
	const Eigen::MatrixXd C0tX = C0.transpose() * X_[0];
	if ( rank == C0.cols() ) return std::vector<Eigen::MatrixXd>{ Value * C0 * (
			C0tCinv.transpose().cwiseProduct(C0tX).sum() * C0tCinv.transpose()
			- C0tCinv.transpose() * C0tX.transpose() * C0tCinv.transpose()
	) };
	if ( rank == C0.cols() - 1 ){
		return std::vector<Eigen::MatrixXd>{ beta * C0 * (
				( u0.transpose() * C0tX * v0 ).value() * C0tCinv.transpose()
				+ C0tX.transpose().cwiseProduct(C0tCinv).sum() * u0v0t
				- u0v0t * ( C0tCinv * C0tX ).transpose()
				- ( C0tX * C0tCinv ).transpose() * u0v0t
		) };
	}
	if ( rank == C0.cols() - 2 ){
		Eigen::MatrixXd M = U0.transpose() * C0tX * V0;
		M(0, 1) *= -1;
		M(1, 0) *= -1;
		std::swap(M(0, 0), M(1, 1));
		return std::vector<Eigen::MatrixXd>{ beta * C0 * U0 * M.transpose() * V0.transpose() };
	}
	return { Eigen::MatrixXd::Zero(C0.rows(), C0.cols()) };
}

Cons0::Cons0(
	std::array<int, 3> Norbs,
	Eigen::MatrixXd overlap,
	std::vector<Eigen::MatrixXd> lower_
): Norbs(Norbs), nbasis(overlap.rows()){
	lower.clear();
	for ( Eigen::MatrixXd& Clower : lower_ ) lower.push_back({
			ObjDeterminant(overlap * Clower)
	});
	Gradient = { Eigen::MatrixXd::Zero(nbasis, Norbs[0] + Norbs[1] + Norbs[2]) };
}

void Cons0::Calculate(std::vector<Eigen::MatrixXd> Cs_, std::vector<int> derivatives){
	std::array<Eigen::MatrixXd, 2> Cs = {
		Cs_[0].leftCols(Norbs[0] + Norbs[1]),
		Eigen::MatrixXd::Zero(nbasis, Norbs[0] + Norbs[2])
	};
	Cs[1] << Cs[0].leftCols(Norbs[0]), Cs[0].rightCols(Norbs[2]);
	for ( int i = 0; i < (int)lower.size(); i++ ){
		lower[i].Calculate({Cs[i]}, derivatives);
	}
	if ( std::count(derivatives.begin(), derivatives.end(), 0) ){
		if ( lower.size() == 1 ) Value = lower[0].Value;
		else Value = lower[0].Value * lower[1].Value;
	}
	if ( std::count(derivatives.begin(), derivatives.end(), 1) ){
		if ( lower.size() == 1 ) Gradient = lower[0].Gradient;
		else{
			const Eigen::MatrixXd Ga = lower[0].Gradient[0] * lower[1].Value;
			const Eigen::MatrixXd Gb = lower[0].Value * lower[1].Gradient[0];
			Gradient[0].leftCols(Norbs[0] + Norbs[1]) = Ga;
			Gradient[0].leftCols(Norbs[0]) += Gb.leftCols(Norbs[0]);
			Gradient[0].rightCols(Norbs[2]) = Gb.rightCols(Norbs[2]);
		}
	}
}

std::vector<Eigen::MatrixXd> Cons0::Hessian(std::vector<Eigen::MatrixXd> dCs_) const{
	std::array<Eigen::MatrixXd, 2> dCs = {
		dCs_[0].leftCols(Norbs[0] + Norbs[1]),
		Eigen::MatrixXd::Zero(nbasis, Norbs[0] + Norbs[2])
	};
	dCs[1] << dCs_[0].leftCols(Norbs[0]), dCs_[0].rightCols(Norbs[2]);
	Eigen::MatrixXd cons_hess = Eigen::MatrixXd::Zero(nbasis, dCs_[0].cols());
	if ( lower.size() == 1 ) cons_hess = lower[0].Hessian({dCs[0]})[0];
	else{
		const Eigen::MatrixXd Ca_hess = (
			lower[0].Hessian({dCs[0]})[0] * lower[1].Value
			+ lower[0].Gradient[0] * lower[1].Gradient[0].cwiseProduct(dCs[1]).sum()
		);
		const Eigen::MatrixXd Cb_hess = (
			lower[0].Gradient[0].cwiseProduct(dCs[0]).sum() * lower[1].Gradient[0]
			+ lower[0].Value * lower[1].Hessian({dCs[1]})[0]
		);
		cons_hess.leftCols( Norbs[0] + Norbs[1] ) += Ca_hess;
		cons_hess.leftCols( Norbs[0] ) += Cb_hess.leftCols( Norbs[0] );
		cons_hess.rightCols( Norbs[2] ) += Cb_hess.rightCols( Norbs[2] );
	}
	return std::vector<Eigen::MatrixXd>{ cons_hess };
}

Cons12::Cons12(
	int Np, Eigen::MatrixXd overlap,
	std::vector<Eigen::MatrixXd> lower_
): Np(Np), nbasis(overlap.rows()), lower_type(lower_.size()){
	lower = std::array<std::array<ObjDeterminant, 2>, 2>{
			std::array<ObjDeterminant, 2>{ ObjDeterminant(overlap * lower_[0]), ObjDeterminant(overlap * lower_[0]) },
			std::array<ObjDeterminant, 2>{ ObjDeterminant(overlap * lower_.back()), ObjDeterminant(overlap * lower_.back()) }
	};
	Gradient = { Eigen::MatrixXd::Zero(nbasis, Np + 2) };
}

void Cons12::Calculate(std::vector<Eigen::MatrixXd> Cs_, std::vector<int> derivatives){
	Eigen::MatrixXd Ca = Cs_[0].leftCols( Np + 1 );
	Eigen::MatrixXd Cb = Ca; Cb.rightCols(1) = Cs_[0].rightCols(1);
	lower[0][0].Calculate({Ca}, derivatives);
	lower[1][1].Calculate({Cb}, derivatives);
	if ( lower_type == 2 ){
		lower[1][0].Calculate({Ca}, derivatives);
		lower[0][1].Calculate({Cb}, derivatives);
	}
	if ( std::count(derivatives.begin(), derivatives.end(), 0) ){
		Value = lower[0][0].Value * lower[1][1].Value;
		if ( lower_type == 2 ) Value += lower[1][0].Value * lower[0][1].Value;
	}
	if ( std::count(derivatives.begin(), derivatives.end(), 1) ){
		Eigen::MatrixXd Ga = lower[0][0].Gradient[0] * lower[1][1].Value;
		Eigen::MatrixXd Gb = lower[0][0].Value * lower[1][1].Gradient[0];
		if ( lower_type == 2 ){
			Ga += lower[0][1].Value * lower[1][0].Gradient[0];
			Gb += lower[0][1].Gradient[0] * lower[1][0].Value;
		}
		Gradient[0].leftCols(Np + 1) = Ga;
		Gradient[0].leftCols(Np) += Gb.leftCols(Np);
		Gradient[0].rightCols(1) = Gb.rightCols(1);
	}
}

std::vector<Eigen::MatrixXd> Cons12::Hessian(std::vector<Eigen::MatrixXd> dCs_) const{
	std::array<Eigen::MatrixXd, 2> dCs = {
		dCs_[0].leftCols(Np + 1),
		dCs_[0].leftCols(Np + 1)
	};
	dCs[1].rightCols(1) = dCs_[0].rightCols(1);
	Eigen::MatrixXd cons_hess = Eigen::MatrixXd::Zero(nbasis, Np + 2);
	Eigen::MatrixXd Ga = (
		lower[0][0].Hessian({dCs[0]})[0] * lower[1][1].Value
		+ lower[0][0].Gradient[0] * lower[1][1].Gradient[0].cwiseProduct(dCs[1]).sum()
	);
	Eigen::MatrixXd Gb = (
		lower[0][0].Gradient[0].cwiseProduct(dCs[0]).sum() * lower[1][1].Gradient[0]
		+ lower[0][0].Value * lower[1][1].Hessian({dCs[1]})[0]
	);
	if ( lower_type == 2 ){
		Ga += (
			lower[0][1].Gradient[0].cwiseProduct(dCs[1]).sum() * lower[1][0].Gradient[0]
			+ lower[0][1].Value * lower[1][0].Hessian({dCs[0]})[0]
		);
		Gb += (
			lower[0][1].Hessian({dCs[1]})[0] * lower[1][0].Value
			+ lower[0][1].Gradient[0] * lower[1][0].Gradient[0].cwiseProduct(dCs[0]).sum()
		);
	}
	cons_hess.leftCols(Np + 1) = Ga;
	cons_hess.leftCols(Np) += Gb.leftCols(Np);
	cons_hess.rightCols(1) += Gb.rightCols(1);
	return std::vector<Eigen::MatrixXd>{ cons_hess };
}

} // namespace HartreeFockKohnSham