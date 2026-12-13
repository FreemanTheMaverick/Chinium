#include <vector>
#include <tuple>

#include "GrandCanonical.h"
#include "ReadInput.h"

GCSCF::GCSCF(): SCF(){
	Temperature = readTemperature();
	ChemicalPotential = readChemicalPotential();
	const std::vector<std::tuple<int, std::vector<double>>> occs = readOcc();
	const int nsets = occs.size() < mwfn.Orbitals.size() ? occs.size() : mwfn.Orbitals.size();
	for ( int set = 0; set < nsets; set++ ){
		const auto& [begin, occ] = occs[set];
		const int end = begin + (int)occ.size();
		for ( int orb = 0; orb < mwfn.getNumBasis(); orb++ ){
			if ( orb < begin ) mwfn.Orbitals[set][orb].Occ = mwfn.Wfntype == 0 ? 2 : 1;
			else if ( begin <= orb && orb < end ) mwfn.Orbitals[set][orb].Occ = occ[orb - begin];
			else mwfn.Orbitals[set][orb].Occ = 0;
		}
	}
};