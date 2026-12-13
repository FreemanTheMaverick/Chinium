#include <fstream>
#include <sstream>
#include <string>
#include <algorithm>
#include <vector>
#include <tuple>

#include "../Macro.h"
#include "../main.h"

double readTemperature(){
	std::ifstream file(inputName);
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

double readChemicalPotential(){
	std::ifstream file(inputName);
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

std::vector<std::tuple<int, std::vector<double>>> readOcc(){
	std::ifstream file(inputName);
	std::string thisline;
	bool found = 0;
	std::vector<std::tuple<int, std::vector<double>>> occs;
	while ( std::getline(file, thisline) && ! found ){
		__To_Upper__(thisline);
		if ( thisline == "OCC" ){
			found = 1;
			while ( std::getline(file, thisline) ){
				std::stringstream ss(thisline);
				int ind1;
				ss >> ind1;
				double o;
				std::vector<double> occ;
				while ( ss >> o ) occ.push_back(o);
				occs.emplace_back(ind1, occ);
			}
		}
	}
	return occs;
}