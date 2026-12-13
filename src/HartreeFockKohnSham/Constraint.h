#pragma once

#include <Eigen/Core>
#include <vector>
#include <array>
#include <Maniverse/Manifold/Manifold.h>

namespace HartreeFockKohnSham{

class ObjDeterminant: public Maniverse::Function{ public:
	Eigen::MatrixXd C0;
	Eigen::MatrixXd C;
	Eigen::MatrixXd C0tC;
	Eigen::MatrixXd C0tCinv;

	int rank = 0;
	double beta = 0.0;

	Eigen::VectorXd u0, v0;
	Eigen::MatrixXd u0v0t;
	Eigen::MatrixXd U0, V0;

	ObjDeterminant() = default;
	ObjDeterminant(Eigen::MatrixXd C0);

	void Calculate(std::vector<Eigen::MatrixXd> C_, std::vector<int> derivatives) override;

	std::vector<Eigen::MatrixXd> Hessian(std::vector<Eigen::MatrixXd> X_) const override;
};

class Cons0: public Maniverse::Function{ public:
	std::array<int, 3> Norbs;
	int nbasis = 0;
	std::vector<ObjDeterminant> lower;

	Cons0(
		std::array<int, 3> Norbs,
		Eigen::MatrixXd overlap,
		std::vector<Eigen::MatrixXd> lower_
	);

	void Calculate(std::vector<Eigen::MatrixXd> Cs_, std::vector<int> derivatives) override;

	std::vector<Eigen::MatrixXd> Hessian(std::vector<Eigen::MatrixXd> dCs_) const override;
};

class Cons12: public Maniverse::Function{ public:
	int Np;
	int nbasis = 0;
	std::array<std::array<ObjDeterminant, 2>, 2> lower;
	int lower_type = 0;

	Cons12(
		int Np, Eigen::MatrixXd overlap,
		std::vector<Eigen::MatrixXd> lower_
	);

	void Calculate(std::vector<Eigen::MatrixXd> Cs_, std::vector<int> derivatives) override;

	std::vector<Eigen::MatrixXd> Hessian(std::vector<Eigen::MatrixXd> dCs_) const override;
};

} // namespace HartreeFockKohnSham