#pragma once

#include "../HartreeFockKohnSham.h"

class GCSCF: public SCF{ public:
	double Temperature, ChemicalPotential;
	GCSCF();
	void Calculate0() override;
	// Calculate1() of SCF is reused.
	void Calculate2() override;
};