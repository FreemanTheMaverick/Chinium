#pragma once

#include <Eigen/Core>
#include <vector>
#include <Maniverse/Manifold/Manifold.h>

#include "SelfConsistentField.h"
#include "AugmentedRoothaanHall.h"

namespace HartreeFockKohnSham{

class ObjBase: public Maniverse::Function{ public:
	Eigen::MatrixXd Ssqrt;
	Eigen::MatrixXd Ssqrtinv;
	Eigen::MatrixXd Hcore;
	SCF* scf;

	int nbasis;

	std::vector<Eigen::MatrixXd> Cs;
	std::vector<Eigen::MatrixXd> Ccanos, Ccano_virs;
	std::vector<Eigen::VectorXd> epss, eps_virs;
	std::vector<Eigen::MatrixXd> Gradients;
	std::vector<Eigen::MatrixXd> Ds, Fs;

	std::vector<Eigen::MatrixXd> Ks, Ls;

	ObjBase(SCF* scf);
    virtual void Calculate(std::vector<Eigen::MatrixXd> C_s, std::vector<int> derivatives) override;
};

class ObjLBFGS : public ObjBase{ public:
	std::vector<Eigen::MatrixXd> Ksqrts, Lsqrts, Ksqrtinvs, Lsqrtinvs;

	using ObjBase::ObjBase;

	void Calculate(std::vector<Eigen::MatrixXd> Cs_, std::vector<int> derivatives) override;
};

class ObjNewtonBase : public ObjBase{ public:
    std::vector<Eigen::MatrixXd> Kinvs, Linvs;

	using ObjBase::ObjBase;

	virtual void Calculate(std::vector<Eigen::MatrixXd> Cs_, std::vector<int> derivatives) override;

    virtual std::vector<Eigen::MatrixXd> DensityHessian(std::vector<Eigen::MatrixXd> dDs) const = 0;

    std::vector<Eigen::MatrixXd> Hessian(std::vector<Eigen::MatrixXd> dCs_) const override;
};

class ObjNewton : public ObjNewtonBase{ public:
	using ObjNewtonBase::ObjNewtonBase;

	void Calculate(std::vector<Eigen::MatrixXd> Cs_, std::vector<int> derivatives) override;

    std::vector<Eigen::MatrixXd> DensityHessian(std::vector<Eigen::MatrixXd> dDs) const override;
};

class ObjARH : public ObjNewtonBase{ public:
    AugmentedRoothaanHall arh = AugmentedRoothaanHall(20, 1);

	using ObjNewtonBase::ObjNewtonBase;

	void Calculate(std::vector<Eigen::MatrixXd> Cs_, std::vector<int> derivatives) override;

    std::vector<Eigen::MatrixXd> DensityHessian(std::vector<Eigen::MatrixXd> dDs) const override;
};

} // namespace HartreeFockKohnSham
