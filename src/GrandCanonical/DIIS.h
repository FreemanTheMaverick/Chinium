#pragma once

#include <Eigen/Core>
#include <tuple>
#include <vector>

class GCSCF;

std::tuple<
	double,
	std::vector<Eigen::VectorXd>,
	std::vector<Eigen::VectorXd>,
	std::vector<Eigen::MatrixXd>
> DIIS_GCSCF(
	GCSCF* gcscf,
	const std::vector<Eigen::VectorXd>& initial_occupations,
	const std::vector<Eigen::MatrixXd>& initial_orbitals,
	int output = 1
);
