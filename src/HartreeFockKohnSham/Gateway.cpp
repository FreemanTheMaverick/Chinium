#include <string>
#include <memory>
#include <cstdio>
#include <libmwfn.h>

#include "../Macro.h"
#include "../main.h"
#include "../Integral.h"
#include "../Grid.h"
#include "../ExchangeCorrelation.h"

#include "ReadInput.h"
#include "SelfConsistentField.h"

const std::array<int, 3> Occ = {2, 1, 1};

namespace{ // Only for R-SCF
	double A(double b, double x, double y){
		return std::sqrt( ( b + x ) / ( b + y ) );
	}

	double F(double b, double d){
		if ( d == 0 || d == 3 ) return 1;
		else if ( d == 1 ) return A(b, 2, 0) * A(b, -1, 1);
		else if ( d == 2 ) return A(b, 0, 2) * A(b, 3, 1);
		else assert(0 && "Why am I here?");
	}

	double Eijji(std::vector<int> b, std::vector<int> d, int i, int j){
		if ( i == j ) return -1;
		if ( i > j ) std::swap(i, j);

		if ( d[i] == 0 || d[j] == 0 ) return 0;
		else if ( d[i] == 3 ){
			if ( d[j] == 1 || d[j] == 2 ) return -1;
			else return -2;
		}else if ( d[j] == 3 ){
			if ( d[i] == 1 || d[i] == 2 ) return -1;
			else return -2;
		}else{
			double prod = d[i] == 1 ? A( b[i], 2, 0 ) : A( b[i], 0, 2 );
			prod *= d[j] == 1 ? A( b[j], -1, 1 ) : A( b[j], 3, 1 );
			for ( int k = i + 1; k < j; k++ ) prod *= F(b[k], d[k]);
			const double phase = d[i] == d[j] ? 1 : -1;
			return - 0.5 * ( 1 + phase * prod );
		}
	}

	std::vector<std::vector<double>> getCouplingCoefficient(std::vector<int> shell_sizes){
		const int nshells = (int)shell_sizes.size();
		int sign = 1;
		std::vector<int> bvec;
		for ( int ishell = 0; ishell < nshells; ishell++ ){
			for ( int shell = 0; shell < shell_sizes[ishell]; shell++ ){
				bvec.push_back( sign );
			}
			sign *= -1;
		}
		const int nact = (int)bvec.size();
		std::vector<int> dist;
		for ( int iorb = 0; iorb < nact; iorb++ ){
			dist.push_back( bvec[iorb] == 1 ? 1 : 2 );
		}
		for ( int iorb = 1; iorb < nact; iorb++ ){
			bvec[iorb] += bvec[iorb - 1];
		}
		std::vector<std::vector<double>> b(nshells, std::vector<double>(nshells));
		for ( int ishell = 0, iorb = 0; ishell < nshells; iorb += shell_sizes[ishell++] ) for ( int jshell = 0, jorb = 0; jshell < nshells; jorb += shell_sizes[jshell++] )
			b[ishell][jshell] = Eijji(bvec, dist, iorb, jorb);
		return b;
	}
}

SCF::SCF(){
	auto [basis, pseudo] = readBasisSet();
	if ( basis.empty() ){
		std::printf("Basis set is not specified; Reusing the coordinates in existent mwfn file %s.\n", mwfnName.c_str());
	}else{
		basis = path + "/BasisSets/" + basis + ".gbs";
		if ( ! pseudo.empty() ) pseudo = path + "/BasisSets/" + pseudo + ".ecp";
		std::printf(
			"Reading basis set file %s and %s ...\n",
			basis.c_str(), pseudo.c_str()
		);
		mwfn.setBasis(basis, pseudo);
	}
	mwfn.NormalizeBasis(1);

	// One-electron integrals
	overlap = Overlap(mwfn.Centers); overlap.calcInt();
	kinetic = Kinetic(mwfn.Centers); kinetic.calcInt();
	nuclear = Nuclear(mwfn.Centers); nuclear.calcInt();

	if ( readWfnType() == -1 ) wfntype = mwfn.Wfntype;
	else wfntype = mwfn.Wfntype = readWfnType();
	if ( mwfn.Orbitals.empty() ){
		mwfn.Orbitals.resize(wfntype == 0 ? 1 : 2);
		for ( std::vector<libmwfn::Orbital>& orbitals : mwfn.Orbitals ){
			orbitals.resize(mwfn.getNumBasis());
			for ( libmwfn::Orbital& orbital : orbitals ){
				orbital.Coeff.resize(mwfn.getNumBasis());
			}
		}
	}

	// Grid, exchange-correlation functional and initial guess
	const std::string grid_str = readGrid();
	const std::string method = readMethod();
	if ( method != "HF" ){
		grid = Grid(&mwfn, grid_str, nthreads, 1);
		if ( grid.SubGridBatches[0][0]->NumGrids == 0 ) throw std::runtime_error("For DFT, you must specify the grid!");
		xc.Read(method, 1);
		grid.setType( xc.Family == "LDA" ? 0 : xc.Family == "GGA" ? 1 : 2 );
		grid.getAO(0, 1);
	}

	// Guessed orbitals
	const std::string guess = readGuess();
	if ( guess == "READ" ) std::printf("Reusing the orbitals in existent mwfn file %s.\n", mwfnName.c_str());
	else if ( guess == "SAP" ){
		std::printf("Using SAP guess.\n");
		SAP sap(mwfn.Centers); sap.calcInt();
		Eigen::GeneralizedSelfAdjointEigenSolver<EigenMatrix> solver;
		solver.compute(kinetic.getMat() + sap.getMat(), overlap.getMat());
		const EigenMatrix C = solver.eigenvectors();
		const EigenMatrix eps = solver.eigenvalues();
		for ( int iset = 0; iset < (int)mwfn.Orbitals.size(); iset++ ){
			mwfn.setCoefficientMatrix(C, {.Set=iset});
			mwfn.setEnergy(eps, {.Set=iset});
		}
	}else std::printf("Unsupported guess method %s!\n", guess.c_str());

	// Numbers of electrons
	int total_nuclear_charges = 0;
	for ( libmwfn::Center& center : mwfn.Centers ) total_nuclear_charges += center.Nuclear_charge;
	if ( guess == "READ" ){
		mwfn.Orbitals = libmwfn::Mwfn(mwfnName).Orbitals;
		Norbs[0] = mwfn.getNumOrbitals({.Type = 0, .OccUpper = 2, .OccLower = 2});
		Norbs[1] = mwfn.getNumOrbitals({.Type = 1, .OccUpper = 1, .OccLower = 1});
		Norbs[2] = mwfn.getNumOrbitals({.Type = 2, .OccUpper = 1, .OccLower = 1});
	}else{
		const int charge = readCharge();
		const auto [a, b] = readSpin();
		const int n = total_nuclear_charges - charge;
		if ( ! ( 
			n >= a + b - 2 &&
			a >= 1 && b >= 1 &&
			( n - a - b + 2 ) % 2 == 0
		) ) throw std::runtime_error("Inconsistent number of electrons!");
		if ( mwfn.Wfntype == 0 ){
			Norbs = { ( n - a - b ) / 2 + 1, a - 1, b - 1};
		}else{
			Norbs = { 0, ( n + a - b ) / 2, ( n - a + b ) / 2 };
		}
		if ( wfntype == 0 ){
			int orb = 0;
			for ( int space = 0; space < 3; space++ ){
				for ( int this_orb = 0; this_orb < Norbs[space]; this_orb++, orb++ ){
					mwfn.Orbitals[0][orb].Occ = Occ[space];
					mwfn.Orbitals[0][orb].Type = space;
				}
			}
			for ( ; orb < mwfn.getNumOrbitals({.Set = 0}); orb++ ){
				mwfn.Orbitals[0][orb].Occ = 0;
				mwfn.Orbitals[0][orb].Type = 0;
			}
		}else{
			for ( int space = 1; space < 3; space++ ){
				int orb = 0;
				for ( ; orb < Norbs[space]; orb++ ){
					mwfn.Orbitals[space - 1][orb].Occ = 1;
					mwfn.Orbitals[space - 1][orb].Type = space;
				}
				for ( ; orb < mwfn.getNumOrbitals({.Set = space - 1}); orb++ ){
					mwfn.Orbitals[space - 1][orb].Occ = 0;
					mwfn.Orbitals[space - 1][orb].Type = space;
				}
			}
		}
	}

	// Orthogonalize orbitals
	mwfn.Overlap = overlap.getMat();
	mwfn.Orthogonalize("Lowdin");

	if ( mwfn.Wfntype != 0 ) throw std::runtime_error("Orthogonality-constrained SCF only supports spin-restricted lower states!");
	if ( wfntype == 0 ){
		if ( Norbs[1] == 1 && Norbs[2] == 1 ) rotype = readRO();
		else rotype = 0;
		std::printf("RO type: %d\n", rotype); // 0 - Normal RO; 1 - 2D Type I; 2 - 2D Type II

		if ( rotype == 0 ) Coupling = getCouplingCoefficient({ Norbs[1], Norbs[2] })[1][0];
		else Coupling = 0;
		std::printf("Restricted open-shell spin-coupling factor: %f\n", Coupling);

		const std::vector<std::string> lower_mwfn_strs = readLower();
		lowers.clear();
		for ( const std::string& lower_mwfn_str : lower_mwfn_strs ){
			libmwfn::Mwfn lower_mwfn(lower_mwfn_str);
			lower_mwfn.Orthogonalize("Gram-Schmidt");
			const Eigen::MatrixXd Cd = lower_mwfn.getCoefficientMatrix({.Set=0, .Type=0, .OccUpper=2, .OccLower=2});
			const Eigen::MatrixXd Ca = lower_mwfn.getCoefficientMatrix({.Set=0, .Type=1, .OccUpper=1, .OccLower=1});
			const Eigen::MatrixXd Cb = lower_mwfn.getCoefficientMatrix({.Set=0, .Type=2, .OccUpper=1, .OccLower=1});
			if ( Ca.cols() == 0 && Cb.cols() == 0 ) lowers.push_back({ Cd });
			else{
				Eigen::MatrixXd Ca_(mwfn.getNumBasis(), Cd.cols() + Ca.cols());
				Eigen::MatrixXd Cb_(mwfn.getNumBasis(), Cd.cols() + Cb.cols());
				Ca_ << Cd, Ca;
				Cb_ << Cd, Cb;
				lowers.push_back({ Ca_, Cb_ });
			}
		}
	}

	if ( ( Norbs[1] == 0 && Norbs[2] == 0 ) || rotype == 2 ){
		xc.Spin = 1;
		grid.setSpin(1);
	}else{
		xc.Spin = 2;
		grid.setSpin(2);
	}
	if ( rotype == 1 ) grid2 = grid;

	int4c2e = std::make_shared<Int4C2E>(mwfn, 1, -1);
	if (xc) int4c2e->EXX = xc.EXX;
	int4c2e->getRepulsionDiag(1);
	int4c2e->getRepulsionLength(1);
	int4c2e->getRepulsionIndices(1);
	int4c2e->getThreadPointers(nthreads, 1);
	int4c2e->CalculateIntegrals(0, 1);
}

std::vector<Eigen::MatrixXd> SCF::couple(std::vector<Eigen::MatrixXd> mats) const{
	if ( mwfn.Wfntype == 0 ){
		const int nrows = mats[0].rows();
		const bool same_rows = std::all_of(
			mats.begin(), mats.end(),
			[nrows](const Eigen::MatrixXd& mat){ return mat.rows() == nrows; }
		);
		if ( !same_rows ) throw std::runtime_error("couple: Matrices must have the same number of rows");
		int ncols = 0;
		for ( Eigen::MatrixXd& mat : mats ) ncols += mat.cols();
		Eigen::MatrixXd bigmat(nrows, ncols);
		for ( int i = 0, j = 0; i < (int)mats.size(); i++ ){
			bigmat.middleCols(j, mats[i].cols()) = mats[i];
			j += mats[i].cols();
		}
		return std::vector<Eigen::MatrixXd>{ bigmat };
	}else{
		return std::vector<Eigen::MatrixXd>{ mats[1], mats[2] };
	}
}

std::vector<Eigen::VectorXd> SCF::couple(std::vector<Eigen::VectorXd> vecs) const{
	if ( mwfn.Wfntype == 0 ){
		Eigen::Index size = 0;
		for (const Eigen::VectorXd& vec : vecs) size += vec.size();
		Eigen::VectorXd bigvec(size);
		Eigen::Index offset = 0;
		for (const Eigen::VectorXd& vec : vecs){
			bigvec.segment(offset, vec.size()) = vec;
			offset += vec.size();
		}
		return std::vector<Eigen::VectorXd>{ bigvec };
	}else{
		return std::vector<Eigen::VectorXd>{ vecs[1], vecs[2] };
	}
}

std::vector<Eigen::MatrixXd> SCF::decouple(std::vector<Eigen::MatrixXd> bigmats) const{
	const int nbasis = bigmats[0].rows();
	if ( mwfn.Wfntype == 0 ){
		const Eigen::MatrixXd& bigmat = bigmats[0];
		std::vector<Eigen::MatrixXd> mats(3, Eigen::MatrixXd::Zero(bigmats[0].rows(), 0));
		for ( int i = 0, col = 0; i < 3; i++ ){
			mats[i] = bigmat.middleCols(col, Norbs[i]);
			col += Norbs[i];
		}
		return mats;
	}else return std::vector<Eigen::MatrixXd>{
		Eigen::MatrixXd::Zero(nbasis, 0),
		bigmats[0], bigmats[1]
	};
}