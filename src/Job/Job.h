#pragma once

#include <unsupported/Eigen/CXX11/Tensor>
#include <string>
#include <libmwfn.h>

#include "../Macro.h"

extern std::string mwfnName;

class Job{ public:
	libmwfn::Mwfn mwfn;

	double Energy = 0;
	Eigen::Tensor<double, 2> Gradient;
	Eigen::Tensor<double, 4> Hessian;

	Job();
	virtual void Calculate0();
	virtual void PostProcess0();
	virtual void Calculate1();
	virtual void PostProcess1();
	virtual void Calculate2();
	virtual void PostProcess2();
};
