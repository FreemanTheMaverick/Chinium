#pragma once

#include <array>
#include <string>
#include <vector>

std::string readGuess();

std::array<std::string, 2> readBasisSet();

int readWfnType();

int readCharge();
std::array<int, 2> readSpin();

std::string readGrid();
std::string readMethod();

std::string readSCF();
int readRO();
std::vector<std::string> readLower();

int readStable();