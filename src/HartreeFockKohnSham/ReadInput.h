#pragma once

#include <string>
#include <tuple>
#include <vector>

std::string readGuess();

std::tuple<std::string, std::string> readBasisSet();

int readWfnType();

int readCharge();
std::array<int, 2> readSpin();

std::string readGrid();
std::string readMethod();

std::string readSCF();
int readRO();
std::vector<std::string> readLower();

int readStable();