#pragma once

#include <Eigen/Core>
#include <tuple>
#include <vector>

class SCF;

std::tuple<double, std::vector<Eigen::VectorXd>, std::vector<Eigen::MatrixXd>> RunSCFDIIS(
	SCF* scf,
	const std::vector<Eigen::MatrixXd>& initial_orbitals,
	int output = 1
);
