#pragma once

#include <vector>
#include <string>
#include <tuple>

std::vector<std::vector<double>> ReadXYZ();

std::vector<std::vector<double>> readOcc(std::string inp);

std::string ReadSCF(std::string inp);

std::string ReadGrid(std::string inp);

std::string ReadMethod(std::string inp);

double ReadTemperature(std::string inp);

double ReadChemicalPotential(std::string inp);
