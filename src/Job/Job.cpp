#include <Eigen/Core>
#include <vector>
#include <tuple>
#include <string>
#include <stdexcept>
#include <libmwfn.h>

#include "../main.h"

#include "Job.h"
#include "ReadInput.h"

std::string mwfnName;

Job::Job(){
	// Mwfn: atomic coordinates, basis and pseudopotentials
	mwfnName = baseName + ".mwfn";
	const std::vector<std::vector<double>> atoms = ReadXYZ();
	if ( atoms.empty() ){
		std::printf("XYZ is not specified; Reusing the coordinates in existent mwfn file %s.\n", mwfnName.c_str());
		mwfn = libmwfn::Mwfn(mwfnName);
	}else{
		std::printf("Setting atomic coordinates given by input file ...\n");
		mwfn.setCenters(atoms);
	}
	mwfn.PrintCenters();
}

void Job::Calculate0(){
	Energy = 0;
}

void Job::Calculate1(){
	Gradient.resize(mwfn.getNumCenters(), 3);
	Gradient.setZero();
}

void Job::Calculate2(){
	Hessian.resize(mwfn.getNumCenters(), 3, mwfn.getNumCenters(), 3);
	Hessian.setZero();
}

void Job::PostProcess0(){
	std::printf("Total energy = %20.12f\n", Energy);
}

void Job::PostProcess1(){
	std::printf("Total gradient:\n");
	for ( int iatom = 0; iatom < mwfn.getNumCenters(); iatom++ ){
		std::printf(
			"| %d %20.12f %20.12f %20.12f\n",
			libmwfn::Z2Name[mwfn.Centers[iatom].Index],
			Gradient(iatom, 0), Gradient(iatom, 1), Gradient(iatom, 2)
		);
	}
}

void Job::PostProcess2(){
	const int n = 3 * mwfn.getNumCenters();
	Eigen::Map<const Eigen::MatrixXd> hess_mat(Hessian.data(), n, n);
	std::printf("Total hessian:\n");
	for ( int i = 0; i < n; i++ ){
		std::printf("|");
		for ( int j = 0; j <= i; j++ ){
			std::printf(" %20.12f", hess_mat(i, j));
		}
		std::printf("\n");
	}
}
