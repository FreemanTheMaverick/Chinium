#include <cmath>
#include <vector>
#include <tuple>
#include <sstream>
#include <fstream>
#include <iostream>		
#include <string>
#include <algorithm>
#include <cctype>
#include <map>

#include "../Macro.h"
#include "../main.h"

bool isEmptyOrAllSpaces(const std::string& s) {
    return std::all_of(s.begin(), s.end(),
                       [](char c) { return c == ' '; });
}

std::vector<std::vector<double>> ReadXYZ(){
	std::vector<std::vector<double>> atoms;
	std::ifstream file(inputName);
	__Name_2_Z__
	std::string thisline;
	bool found = 0;
	int natoms = 0;
	while ( std::getline(file, thisline) && ! found ){
		__To_Upper__(thisline);
		if ( thisline == "XYZ" ){
			found = 1;
			std::getline(file, thisline);
			__To_Upper__(thisline);
			if ( thisline == "READ" ) return {};
			std::stringstream ss(thisline);
			ss >> natoms;
			if ( natoms <= 0 ) throw std::runtime_error("Invalid number of atoms!");
			atoms.resize(natoms);
			for ( int iatom = 0; iatom < natoms; iatom++ ){
				std::getline(file, thisline);
				__To_Upper__(thisline);
				if ( thisline.length() == 0 ) throw std::runtime_error("Missing atom!");
				std::stringstream ss_(thisline);
				std::string symbol; ss_ >> symbol;
				const double Z = Name2Z[symbol];
				double x; ss_ >> x;
				double y; ss_ >> y;
				double z; ss_ >> z;
				atoms[iatom] = {
					Z, Z,
					x * __angstrom2bohr__,
					y * __angstrom2bohr__,
					z * __angstrom2bohr__
				};
			}
		}
	}
	if ( ! found ) throw std::runtime_error("Missing atomic coordinates");
	return atoms;
}

std::vector<std::vector<double>> readOcc(std::string inp){
	std::ifstream file(inp);
	std::string thisline;
	bool found = 0;
	std::vector<std::vector<double>> occ;
	while ( std::getline(file, thisline) && ! found ){
		if ( ! found ){
			__To_Upper__(thisline);
			if ( thisline == "OCC" ) found = 1;
		}else{
			if ( ! isEmptyOrAllSpaces(thisline) ){
				std::vector<double> thisocc;
				std::stringstream ss(thisline);
				double n = 0;
				while ( ss >> n ) thisocc.push_back(n);
				occ.push_back(thisocc);
			}else break;
		}
	}
	return occ;
}

std::string ReadGrid(std::string inp){
	std::ifstream file(inp);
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

std::string ReadMethod(std::string inp){
	std::ifstream file(inp);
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

int ReadDerivative(std::string inp){
	std::ifstream file(inp);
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

double ReadTemperature(std::string inp){
	std::ifstream file(inp);
	std::string thisline;
	bool found = 0;
	double temperature = 0;
	while ( std::getline(file, thisline) && ! found ){
		__To_Upper__(thisline);
		if ( thisline == "TEMPERATURE" ){
			found = 1;
			std::getline(file, thisline);
			std::stringstream ss(thisline);
			if ( thisline.length() == 0 ) throw std::runtime_error("Missing temperature!");
			ss >> temperature;
		}
	}
	if ( temperature < 0 ) throw std::runtime_error("Invalid temperature!");
	return temperature;
}

double ReadChemicalPotential(std::string inp){
	std::ifstream file(inp);
	std::string thisline;
	bool found = 0;
	double chemicalpotential = 0;
	while ( std::getline(file, thisline) && ! found ){
		__To_Upper__(thisline);
		if ( thisline == "CHEMICALPOTENTIAL" ){
			found = 1;
			std::getline(file, thisline);
			std::stringstream ss(thisline);
			if ( thisline.length() == 0 ) throw std::runtime_error("Missing chemical potential!");
			ss >> chemicalpotential;
		}
	}
	return chemicalpotential;
}
