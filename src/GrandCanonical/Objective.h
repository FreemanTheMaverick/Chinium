#pragma once

#include <Eigen/Core>
#include <exception>
#include <vector>
#include <Maniverse/Manifold/Manifold.h>

#include "../HartreeFockKohnSham/AugmentedRoothaanHall.h"
#include "GrandCanonical.h"

namespace GrandCanonical{

constexpr double Eta = 1e-8;
constexpr double Eta2 = 1e-6;

class OneMoreOccupied: public std::exception{ public:
	const char* what() const throw() override{
		return "One active orbital is set to occupied!";
	}
};

class OneMoreVirtual: public std::exception{ public:
	const char* what() const throw() override{
		return "One active orbital is set to virtual!";
	}
};

class ObjBase: public Maniverse::Function{ public:
	Eigen::MatrixXd Ssqrt;
	Eigen::MatrixXd Ssqrtinv;
	Eigen::MatrixXd Hcore;
	GCSCF* gcscf;

	int nbasis;
	int No = 0;
	int Na = 0;
	int Nv = 0;
	int output;

	Eigen::MatrixXd C_oa;
	Eigen::MatrixXd C_oa_cano;
	Eigen::MatrixXd C_a;
	Eigen::MatrixXd C_v;
	Eigen::MatrixXd D;
	Eigen::MatrixXd F;
	Eigen::VectorXd Eps_oav;
	Eigen::VectorXd Eps_cano;
	Eigen::VectorXd Occ_a;
	Eigen::VectorXd Occ_oa;
	Eigen::MatrixXd K, L;

	ObjBase(GCSCF* gcscf, int output = 1);
	virtual void Calculate(std::vector<Eigen::MatrixXd> X, std::vector<int> derivatives) override;
};

class ObjLBFGS: public ObjBase{ public:
	Eigen::MatrixXd Ksqrt, Ksqrtinv, Lsqrt, Lsqrtinv;

	using ObjBase::ObjBase;

	void Calculate(std::vector<Eigen::MatrixXd> X, std::vector<int> derivatives) override;
};

class ObjNewtonBase: public ObjBase{ public:
	Eigen::MatrixXd Kinv, Linv;

	using ObjBase::ObjBase;

	virtual void Calculate(std::vector<Eigen::MatrixXd> X, std::vector<int> derivatives) override;

	virtual Eigen::MatrixXd DensityHessian(Eigen::MatrixXd dD) const = 0;

	std::vector<Eigen::MatrixXd> Hessian(std::vector<Eigen::MatrixXd> dX) const override;
};

class ObjNewton: public ObjNewtonBase{ public:
	using ObjNewtonBase::ObjNewtonBase;

	void Calculate(std::vector<Eigen::MatrixXd> X, std::vector<int> derivatives) override;

	Eigen::MatrixXd DensityHessian(Eigen::MatrixXd dD) const override;
};

class ObjARH: public ObjNewtonBase{ public:
	AugmentedRoothaanHall arh = AugmentedRoothaanHall(20, 1);

	using ObjNewtonBase::ObjNewtonBase;

	void Calculate(std::vector<Eigen::MatrixXd> X, std::vector<int> derivatives) override;

	Eigen::MatrixXd DensityHessian(Eigen::MatrixXd dD) const override;
};

} // namespace GrandCanonical
