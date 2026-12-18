#pragma once

#include <Eigen/Core>
#include <unsupported/Eigen/CXX11/Tensor>
#include <array>
#include <memory>
#include <utility>
#include <vector>
#include <stdexcept>
#include <libmwfn.h>

namespace libint2 {
	enum class Operator;
	class Engine;
	class BasisSet;
}

class Int2C1E{ public:
	libint2::Operator op;
	bool geom_dependent;
	int dim = 1;

	int natoms;
	std::vector<int> shell2atom;
	int nbasis;
	std::vector<int> shell2bf;

	std::unique_ptr<libint2::BasisSet> obs;
	Int2C1E();
	Int2C1E(std::vector<libmwfn::Center>& centers);
	virtual ~Int2C1E();
	Int2C1E(const Int2C1E&) = delete;
	Int2C1E& operator=(const Int2C1E&) = delete;
	Int2C1E(Int2C1E&&) noexcept;
	Int2C1E& operator=(Int2C1E&&) noexcept;

	virtual void setParams(libint2::Engine& /* engine */) const{};

	Eigen::Tensor<double, 3> Int;
	void calcInt();

	Eigen::Map<const Eigen::MatrixXd> getMat(int ind=0) const;

	Eigen::Tensor<double, 2> contractGrad(Eigen::MatrixXd& D) const;
	Eigen::Tensor<double, 4> contractGrad(Eigen::Tensor<double, 4>& D) const;
	Eigen::Tensor<double, 4> contractHess(Eigen::MatrixXd& D) const;
};

class Overlap : public Int2C1E{ public:
	Overlap() = default;
	Overlap(std::vector<libmwfn::Center>& centers);
};

class Kinetic : public Int2C1E{ public:
	Kinetic() = default;
	Kinetic(std::vector<libmwfn::Center>& centers);
};

class Nuclear : public Int2C1E{ public:
	std::vector<std::pair<double, std::array<double, 3>>> libint2charges = {};
	Nuclear() = default;
	Nuclear(std::vector<libmwfn::Center>& centers);
	void setParams(libint2::Engine& engine) const override;
};

class SAP : public Int2C1E{ public:
	std::vector<std::pair<double, std::array<double, 3>>> libint2charges = {};
	std::vector<int> sap_atomic_numbers = {};
	SAP() = default;
	SAP(std::vector<libmwfn::Center>& centers);
	void setParams(libint2::Engine& engine) const override;
};

class Coulomb : public Int2C1E{ public:
	Coulomb() = default;
	Coulomb(std::vector<libmwfn::Center>& centers);
};

class GridNuclear : public Int2C1E{ public:
	double grid[3];
	GridNuclear() = default;
	GridNuclear(std::vector<libmwfn::Center>& centers);
	void setParams(libint2::Engine& engine) const override;
};