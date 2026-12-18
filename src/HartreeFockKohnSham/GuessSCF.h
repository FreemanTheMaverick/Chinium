#pragma once

#include <string>
#include <libmwfn.h>

#include "../Grid.h"

void GuessSCF(libmwfn::Mwfn& mwfn, Eigen::MatrixXd Hcore, Eigen::MatrixXd S, Grid& grid, std::string guess, const bool output);
