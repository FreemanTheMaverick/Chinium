#include <libint2.hpp>
#include <vector>
#include <memory>
#include <libmwfn.h>

#include "Integral.h"

Integral::Integral(){
	op = libint2::Operator::overlap;
	obs = nullptr;
}

Integral::Integral(std::vector<libmwfn::Center>& centers){
	natoms = (int)centers.size();
	std::vector<libint2::Shell> libint2shells = {};
	shell2atom = {};
	int iatom = 0;
	for ( libmwfn::Center& center : centers ){
		for ( libmwfn::Shell& shell : center.Shells ){
			const int l = std::abs(shell.Type);
			const bool pure = ( shell.Type < 0 );
			libint2::svector<double> exponents = {};
			libint2::svector<double> coefficients = {};
			for ( int i = 0; i < shell.getNumPrims(); i++ ){
				exponents.push_back(shell.Exponents[i]);
				coefficients.push_back(shell.Coefficients[i]);
			}
			libint2shells.push_back(libint2::Shell(\
					exponents, {{l, pure, coefficients}}, {
						center.Coordinates[0],
						center.Coordinates[1],
						center.Coordinates[2]
					}, 1
			));
			shell2atom.push_back(iatom);
		}
		iatom++;
	}
	obs = std::make_unique<libint2::BasisSet>(libint2shells);
	nbasis = libint2::nbf(*obs);
}

Integral::~Integral() = default;
Integral::Integral(Integral&&) noexcept = default;
Integral& Integral::operator=(Integral&&) noexcept = default;