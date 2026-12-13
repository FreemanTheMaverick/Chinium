#include <string>
#include <fstream>
#include <sstream>
#include <tuple>
#include <algorithm>
#include <vector>
#include <array>

#include "../Macro.h"
#include "../main.h"

std::string readGuess(){
	std::ifstream file(inputName);
	std::string thisline;
	bool found = 0;
	std::string guess = "SAP";
	while ( std::getline(file, thisline) && ! found ){
		__To_Upper__(thisline);
		if ( thisline == "GUESS" ){
			found = 1;
			std::getline(file, thisline);
			__To_Upper__(thisline);
			if ( thisline.length() == 0 ) throw std::runtime_error("Missing guess!");
			std::stringstream ss(thisline);
			ss >> guess;
		}
	}
	if ( guess != "SAP" && guess != "READ" ) throw std::runtime_error("Invalid guess!");
	return guess;
}

std::array<std::string, 2> readBasisSet(){
	std::ifstream file(inputName);
	std::string basis, pseudo;
	std::string thisline;
	bool found = 0;
	while ( std::getline(file, thisline) && ! found ){
		__To_Upper__(thisline);
		if ( thisline == "BASIS" ){
			found = 1;
			std::getline(file, thisline);
			std::string thisline_ = thisline;
			__To_Upper__(thisline_);
			if ( thisline_ == "READ" )
				return {"", ""};
			std::stringstream ss(thisline);
			ss >> basis >> pseudo;
		}
	}
	if ( basis.length() == 0 ) throw std::runtime_error("Missing basis set name!");
	return {basis, pseudo};
}

int readWfnType(){
	std::ifstream file(inputName);
	std::string thisline;
	bool found = 0;
	int wfntype = -1;
	while ( std::getline(file, thisline) && ! found ){
		__To_Upper__(thisline);
		if ( thisline == "WFNTYPE" ){
			found = 1;
			std::getline(file, thisline);
			if ( thisline.length() == 0 ) throw std::runtime_error("Missing WfnType!");
			std::stringstream ss(thisline);
			ss >> wfntype;
		}
	}
	if ( wfntype != -1 && wfntype != 0 && wfntype != 1 && wfntype != 2 ) std::runtime_error("Invalid type of wavefunction!");
	return wfntype;
}

int readCharge(){
	std::ifstream file(inputName);
	std::string thisline;
	bool found = 0;
	int charge = 0;
	while ( std::getline(file, thisline) && ! found ){
		__To_Upper__(thisline);
		if ( thisline == "Charge" ){
			found = 1;
			std::getline(file, thisline);
			if ( thisline.length() == 0 ) throw std::runtime_error("Missing charge!");
			std::stringstream ss(thisline);
			ss >> charge;
		}
	}
	return charge;
}

std::array<int, 2> readSpin(){
	std::ifstream file(inputName);
	std::string thisline;
	bool found = 0;
	int a = 1; int b = 1;
	while ( std::getline(file, thisline) && ! found ){
		__To_Upper__(thisline);
		if ( thisline == "SPIN" ){
			found = 1;
			std::getline(file, thisline);
			if ( thisline.length() == 0 ) throw std::runtime_error("Missing spin!");
			std::stringstream ss(thisline);
			ss >> a >> b;
		}
	}
	if ( a < 1 || b < 1 ) throw std::runtime_error("Invalid spin!");
	return {a, b};
}

std::string readGrid(){
	std::ifstream file(inputName);
	std::string thisline;
	bool found = 0;
	std::string grid = "";
	while ( std::getline(file, thisline) && ! found ){
		__To_Upper__(thisline);
		if ( thisline == "GRID" ){
			found = 1;
			std::getline(file, thisline);
			__To_Upper__(thisline);
			if ( thisline.length() == 0 ) throw std::runtime_error("Missing grid!");
			std::stringstream ss(thisline);
			ss >> grid;
		}
	}
	return grid;
}

std::string readMethod(){
	std::ifstream file(inputName);
	std::string thisline;
	bool found = 0;
	std::string method = "HF";
	while ( std::getline(file, thisline) && ! found ){
		__To_Upper__(thisline);
		if ( thisline == "METHOD" ){
			found = 1;
			std::getline(file, thisline);
			__To_Upper__(thisline);
			if ( thisline.length() == 0 ) throw std::runtime_error("Missing method!");
			std::stringstream ss(thisline);
			ss >> method;
		}
	}
	return method;
}

std::string readSCF(){
	std::ifstream file(inputName);
	std::string thisline;
	bool found = 0;
	std::string scf = "DIIS";
	while ( std::getline(file, thisline) && ! found ){
		__To_Upper__(thisline);
		if ( thisline == "SCFTYPE" ){
			found = 1;
			std::getline(file, thisline);
			__To_Upper__(thisline);
			if ( thisline.length() == 0 ) throw std::runtime_error("Missing SCF TYPE!");
			std::stringstream ss(thisline);
			ss >> scf;
		}
	}
	if ( scf != "DIIS" && scf != "NEWTON" && scf != "ARH" && scf != "LBFGS" && scf != "DRY" ) throw std::runtime_error("Invalid SCF type!");
	return scf;
}

int readStable(){
	std::ifstream file(inputName);
	std::string thisline;
	bool found = 0;
	int stable = 0; // 0 for spin-restricted, 1 for spin-unrestricted, -1 for depending on nelec and spin.
	while ( std::getline(file, thisline) && ! found ){
		std::transform(thisline.begin(), thisline.end(), thisline.begin(), ::toupper);
		if ( thisline == "STABLE" ){
			found = 1;
			std::getline(file, thisline);
			if ( thisline.length() == 0 ) throw std::runtime_error("Missing Stable!");
			std::stringstream ss(thisline);
			ss >> stable;
		}
	}
	if ( stable < 0 ) throw std::runtime_error("Invalid number of stability check vectors!");
	return stable;
}

int readRO(){
	std::ifstream file(inputName);
	std::string thisline;
	bool found = 0;
	int tdtype = 0;
	while ( std::getline(file, thisline) && ! found ){
		__To_Upper__(thisline);
		if ( thisline == "ROTYPE" ){
			found = 1;
			std::getline(file, thisline);
			__To_Upper__(thisline);
			if ( thisline.length() == 0 ) throw std::runtime_error("Missing two-determinant ROKS type!");
			std::stringstream ss(thisline);
			ss >> tdtype;
		}
	}
	if ( tdtype != 0 && tdtype != 1 && tdtype != 2 ) throw std::runtime_error("Invalid two-determinant ROKS type!");
	return tdtype;
}

std::vector<std::string> readLower(){
	std::ifstream file(inputName);
	std::string thisline;
	bool found = 0;
	int nlowers = 0;
	std::vector<std::string> lowers;
	while ( std::getline(file, thisline) && ! found ){
		std::transform(thisline.begin(), thisline.end(), thisline.begin(), ::toupper);
		if ( thisline == "LOWER" ){
			found = 1;
			std::getline(file, thisline);
			std::stringstream ss(thisline);
			ss >> nlowers;
			if ( nlowers < 0 ) throw std::runtime_error("Invalid number of lower states!");
			lowers.resize(nlowers);
			for ( int ilower = 0; ilower < nlowers; ilower++ ){
				std::getline(file, thisline);
				std::stringstream ss(thisline);
				std::string mwfn_str;
				ss >> mwfn_str;
				lowers[ilower] = mwfn_str;
			}
		}
	}
	return lowers;
}