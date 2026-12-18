#pragma once

#include <vector>
#include <memory>
#include <libmwfn.h>

namespace libint2 {
	enum class Operator;
	class Engine;
	class BasisSet;
}

class Integral{ public:
	libint2::Operator op;
	bool geom_dependent;
	int dim = 1;

	int natoms;
	std::vector<int> shell2atom;
	int nbasis;
	std::vector<int> shell2bf;
	std::unique_ptr<libint2::BasisSet> obs;

	Integral();
	Integral(std::vector<libmwfn::Center>& centers);
	virtual ~Integral();
	Integral(const Integral&) = delete;
	Integral& operator=(const Integral&) = delete;
	Integral(Integral&&) noexcept;
	Integral& operator=(Integral&&) noexcept;

	virtual void setParams(libint2::Engine& /* engine */) const{};
};