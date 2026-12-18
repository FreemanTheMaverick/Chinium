#pragma once

#include <Eigen/Core>
#include <array>
#include <string>
#include <memory>
#include <libmwfn.h>

#include "../Macro.h"
#include "../Job.h"
#include "../Integral.h"
#include "../Grid.h"
#include "../ExchangeCorrelation.h"

extern const std::array<int, 3> Occ;

class SCF : public Job{ public:
	int wfntype = 0;
	int rotype = 0;
	double Coupling = 0;
	std::array<int, 3> Norbs;
	std::vector<std::vector<Eigen::MatrixXd>> lowers;
	Overlap overlap;
	Kinetic kinetic;
	Nuclear nuclear;
	std::shared_ptr<Int4C2E> int4c2e;
	ExchangeCorrelation xc;
	Grid grid, grid2;

	std::vector<Eigen::VectorXd> dEs; // For data reuse in GC-DFT
	std::vector<Eigen::MatrixXd> dFs;

	SCF();
	std::vector<Eigen::MatrixXd> couple(std::vector<Eigen::MatrixXd> mats) const;
	std::vector<Eigen::VectorXd> couple(std::vector<Eigen::VectorXd> vecs) const;
	std::vector<Eigen::MatrixXd> decouple(std::vector<Eigen::MatrixXd> mat) const;
	virtual void Calculate0() override;
	virtual void PostProcess0() override;
	virtual void Calculate1() override;
	virtual void Calculate2() override;
};
