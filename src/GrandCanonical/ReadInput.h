#pragma once

#include <vector>
#include <tuple>

double readTemperature();
double readChemicalPotential();
std::vector<std::tuple<int, std::vector<double>>> readOcc();