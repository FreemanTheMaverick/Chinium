#pragma once

#include <Eigen/Core>
#include <vector>
#include <array>
#include <Maniverse/Manifold/Manifold.h>

#include "Determinant.h"

namespace HartreeFockKohnSham{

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