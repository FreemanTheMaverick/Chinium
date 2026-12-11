#include <string>
#include <memory>
#include <cmath>
#include <cstdio>
#include <sstream>
#include <fstream>
#include <iostream>
#include <algorithm>
#include <stdexcept>

#include "Macro.h"
#include "Job.h"
#include "HartreeFockKohnSham.h"
#include "GrandCanonical.h"

std::string inputName;
std::string baseName;
std::string path;
int nthreads = 1;

int readNumThreads(){
	std::ifstream file(inputName);
	std::string thisline;
	bool found = 0;
	int nthreads = 1;
	while ( std::getline(file, thisline) && ! found ){
		__To_Upper__(thisline);
		if ( thisline == "NTHREADS" ){
			found = 1;
			std::getline(file, thisline);
			if ( thisline.length() == 0 ) throw std::runtime_error("Missing nthreads!");
			std::stringstream ss(thisline);
			ss >> nthreads;
		}
	}
	if ( nthreads < 0 ) throw std::runtime_error("Invalid number of threads!");
	return nthreads;
}

std::string readJobType(){
	std::ifstream file(inputName);
	std::string thisline;
	bool found = 0;
	std::string jobtype = "SCF";
	while ( std::getline(file, thisline) && ! found ){
		__To_Upper__(thisline);
		if ( thisline == "JOBTYPE" ){
			found = 1;
			std::getline(file, thisline);
			__To_Upper__(thisline);
			if ( thisline.length() == 0 ) throw std::runtime_error("Missing job type!");
			std::stringstream ss(thisline);
			ss >> jobtype;
		}
	}
	return jobtype;
}

int readDerivative(){
	std::ifstream file(inputName);
	std::string thisline;
	bool found = 0;
	double order = 0;
	while ( std::getline(file, thisline) && ! found ){
		__To_Upper__(thisline);
		if ( thisline == "DERIVATIVE" ){
			found = 1;
			std::getline(file, thisline);
			if ( thisline.length() == 0 ) throw std::runtime_error("Missing derivative!");
			std::stringstream ss(thisline);
			ss >> order;
		}
	}
	if ( order < 0 ) throw std::runtime_error("Invalid order of derivative!");
	return order;
}

int main(int /*argc*/, char* argv[]){
	std::printf("*** Chinium started ***\n");
	if ( !std::getenv("CHINIUM_PATH") ) throw std::runtime_error("Environment variable CHINIUM_PATH is not set!");
	path = std::getenv("CHINIUM_PATH");
	std::printf("Environment variable CHINIUM_PATH is %s. Check whether it is correct.\n", path.c_str());

	// File names
	inputName = argv[1];
	size_t suffix_pos = inputName.find_last_of('.');
	if ( suffix_pos != std::string::npos ) baseName = inputName.substr(0, suffix_pos);

	// Number of threads
	nthreads = readNumThreads();

	// Determinining the job type
	const std::string jobtype = readJobType();
	std::unique_ptr<Job> job;
	if ( jobtype == "SCF" ) job = std::make_unique<SCF>();
	else if ( jobtype == "GCSCF" ) job = std::make_unique<GCSCF>();
	else throw std::runtime_error("Unsupported job type!");

	// Running the job
	const int derivative = readDerivative();
	if ( derivative >= 0 ){
		job->Calculate0();
		job->PostProcess0();
	}
	if ( derivative >= 1 ){
		job->Calculate1();
		job->PostProcess1();
	}
	if ( derivative >= 2 ){
		job->Calculate2();
		job->PostProcess2();
	}

	std::printf("*** Chinium terminated normally ***\n");
	return 0;
}
