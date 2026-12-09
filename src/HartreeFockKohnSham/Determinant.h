#pragma once

#include <Eigen/Dense>
#include <vector>
#include <Maniverse/Manifold/Manifold.h>

class ObjDeterminant: public Maniverse::Function{ public:
	Eigen::MatrixXd C0 = Eigen::MatrixXd::Zero(0, 0);
	Eigen::MatrixXd C = Eigen::MatrixXd::Zero(0, 0);
	Eigen::MatrixXd C0tC = Eigen::MatrixXd::Zero(0, 0);
	Eigen::MatrixXd C0tCinv = Eigen::MatrixXd::Zero(0, 0);
	int rank = 0;

	// Rank-deficient
	double beta = 0;

	// Rank-deficient 1
	Eigen::VectorXd u0 = Eigen::VectorXd::Zero(0);
	Eigen::VectorXd v0 = Eigen::VectorXd::Zero(0);
	Eigen::MatrixXd u0v0t = Eigen::MatrixXd::Zero(0, 0);

	// Rank-deficient 2
	Eigen::MatrixXd U0 = Eigen::MatrixXd::Zero(0, 0);
	Eigen::MatrixXd V0 = Eigen::MatrixXd::Zero(0, 0);

	ObjDeterminant() = default;
	ObjDeterminant(Eigen::MatrixXd C0);

	void Calculate(std::vector<Eigen::MatrixXd> C_, std::vector<int> derivatives) override;

	std::vector<Eigen::MatrixXd> Hessian(std::vector<Eigen::MatrixXd> X_) const override;
};
