#include <Eigen/Core>
#include <unsupported/Eigen/CXX11/Tensor>
#include <libint2.hpp>
#include <array>
#include <chrono>
#include <cstdio>
#include <typeinfo>
#include <memory>
#include <utility>
#include <vector>
#include <stdexcept>

#include "../Macro.h"

#include "Int2C1E.h"

Int2C1E::Int2C1E(){
	op = libint2::Operator::overlap;
	obs = nullptr;
}

Int2C1E::~Int2C1E() = default;
Int2C1E::Int2C1E(Int2C1E&&) noexcept = default;
Int2C1E& Int2C1E::operator=(Int2C1E&&) noexcept = default;

Int2C1E::Int2C1E(std::vector<libmwfn::Center>& centers){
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

void Int2C1E::calcInt(){
	const auto start = __now__;
	libint2::initialize();
	Int.resize(nbasis, nbasis, dim); Int.setZero();
	shell2bf.assign(obs->shell2bf().begin(), obs->shell2bf().end()); // Feeding the index of a shell to 'shell2bf' returns the index of the first basis function of that shell among all basis functions.
	libint2::Engine engine(op, obs->max_nprim(), obs->max_l());
	setParams(engine);
	const auto& buf_vec = engine.results(); // Preallocating memory for integrals.
	for ( short int s1 = 0; s1 < (short int)obs->size(); s1++ ){ // Looping over all shells.
		const short int bf1_first = shell2bf[s1];
		const short int n1 = (*obs)[s1].size(); // Number of basis functions in a shell.
		for ( short int s2 = 0; s2 <= s1; s2++ ){ // Looping over all shells, avoiding replication.
			engine.compute((*obs)[s1], (*obs)[s2]); // Calculating integrals of basis functions in those two shells.
			//const auto ints_shellset = buf_vec[0]; // Integrals of this shell pair are stored in memory location buf_vec.
			//if (ints_shellset == nullptr) continue; // If there are no integrals at all, continue. Will this ever happen?
			const short int bf2_first = shell2bf[s2];
			const short int n2 = (*obs)[s2].size();
			for ( short int f1 = 0; f1 < n1; f1++ ){ // Looping over all basis functions in shell 1.
				const short int bf1 = bf1_first + f1; // Index of the basis function among all basis functions.
				for ( short int f2 = 0; f2 < n2; f2++ ){ // Looping over all basis functions in shell 2.
					const short int bf2 = bf2_first + f2;
					if ( bf2 > bf1 ) continue; // Considering only unique pairs of basis functions.
					for ( short int imat = 0; imat < dim; imat++ ){
						if (buf_vec[imat] == nullptr) continue; // If there are no integrals at all, continue. Will this ever happen?
						Int(bf1, bf2, imat) = buf_vec[imat][f1 * n2 + f2];
						Int(bf2, bf1, imat) = buf_vec[imat][f1 * n2 + f2]; // One-electron integral matrix is symmetric.
					}
				}
			}
		}
	}
	libint2::finalize();
	std::printf("%s::calcInt: %.6f s\n", typeid(*this).name(), __duration__(start, __now__));
}

Eigen::Map<const Eigen::MatrixXd> Int2C1E::getMat(int ind) const{
	if ( ind >= dim ) throw std::runtime_error("Index out of bounds");
	const Eigen::Index rows = Int.dimension(0);
	const Eigen::Index cols = Int.dimension(1);
	return Eigen::Map<const Eigen::MatrixXd>(
		Int.data() + ind * rows * cols, rows, cols
	);
}

Eigen::Tensor<double, 2> Int2C1E::contractGrad(Eigen::MatrixXd& D) const{
	Eigen::Tensor<double, 4> Dtensor(nbasis, nbasis, 1, 1);
	std::memcpy(Dtensor.data(), D.data(), 8 * nbasis * nbasis);
	const Eigen::Tensor<double, 4> result4 = contractGrad(Dtensor);
	Eigen::Tensor<double, 2> result2(3, natoms);
	std::memcpy(result2.data(), result4.data(), 8 * nbasis * nbasis);
	return result2;
}

#define __Loop_Over_XYZ__(iatom, position){\
	for ( short int f1 = 0, f12 = 0; f1 != n1; f1++ ){\
		const short int bf1 = bf1_first + f1;\
		for ( short int f2 = 0; f2 != n2; f2++, f12++ ){\
			const short int bf2 = bf2_first + f2;\
			if ( bf2 <= bf1 ){\
				for ( short int xyz = 0; xyz < 3; xyz++ ){\
					if ( buf_vec[3 * (position) + xyz] == nullptr ) continue;\
					for ( short int d_atom = 0; d_atom < D.dimension(3); d_atom++ )\
						for ( short int d_xyz = 0; d_xyz < D.dimension(2); d_xyz++ ){\
							double density = D(bf1, bf2, d_xyz, d_atom);\
							if ( bf1 != bf2 ) density += D(bf2, bf1, d_xyz, d_atom);\
							result(xyz, iatom, d_xyz, d_atom) +=\
								buf_vec[3 * (position) + xyz][f12] * density;\
						}\
				}\
			}\
		}\
	}\
}

Eigen::Tensor<double, 4> Int2C1E::contractGrad(Eigen::Tensor<double, 4>& D) const{
	const auto start = __now__;
	Eigen::Tensor<double, 4> result(3, natoms, D.dimension(2), D.dimension(3));
	result.setZero();

	libint2::initialize();
	libint2::Engine engine(op, obs->max_nprim(), obs->max_l(), 1);
	setParams(engine);
	const auto& buf_vec = engine.results();
	for ( short int s1 = 0; s1 != (short int)obs->size(); s1++ ){
		const short int atom1 = shell2atom[s1];
		const short int bf1_first = shell2bf[s1];
		const short int n1 = (*obs)[s1].size();
		for ( short int s2 = 0; s2 <= s1; s2++ ){
			const short int atom2 = shell2atom[s2];
			if ( !geom_dependent && atom1 == atom2 ) continue;
			const short int bf2_first = shell2bf[s2];
			const short int n2 = (*obs)[s2].size();
			engine.compute((*obs)[s1], (*obs)[s2]);
			__Loop_Over_XYZ__(atom1, 0)
			__Loop_Over_XYZ__(atom2, 1)
			if ( geom_dependent )
				for ( short int iatom = 0; iatom < natoms; iatom++ )
					__Loop_Over_XYZ__(iatom, iatom + 2)
		}
	}
	libint2::finalize();
	std::printf("%s::contractGrad: %.6f s\n", typeid(*this).name(), __duration__(start, __now__));
	return result;
}

Eigen::Tensor<double, 4> Int2C1E::contractHess(Eigen::MatrixXd& D) const{
	const auto start = __now__;
	Eigen::MatrixXd hessian(3 * natoms, 3 * natoms);
	int atomlist[] = {114, 514};
	libint2::initialize();
	libint2::Engine engine(op, obs->max_nprim(), obs->max_l(), 2);
	setParams(engine);
	const auto& buf_vec = engine.results();
	for ( short int s1 = 0; s1 != (short int)obs->size(); s1++ ){
		atomlist[0] = shell2atom[s1];
		const short int bf1_first = shell2bf[s1];
		const short int n1 = (*obs)[s1].size();
		for ( short int s2 = 0; s2 <= s1; s2++ ){
			atomlist[1] = shell2atom[s2];
			if ( !geom_dependent && atomlist[0] == atomlist[1] ) continue;
			const short int bf2_first = shell2bf[s2];
			const short int n2 = (*obs)[s2].size();
			engine.compute((*obs)[s1], (*obs)[s2]);
			if ( !buf_vec[0] ) continue;
			for ( short int f1 = 0, f12 = 0; f1 < n1; f1++ ){
				const short int bf1 = bf1_first + f1;
				for ( short int f2 = 0; f2 < n2; f2++, f12++ ){
					const short int bf2 = bf2_first + f2;
					if ( bf2 <= bf1 ){
						const double tmp = ((bf1==bf2)?1:2) * D(bf1, bf2);
						int xpert = 114514;
						int ypert = 1919810;
						if ( geom_dependent ) for ( int p = 0, ptqs = 0; p < 2 + natoms; p++ ) for ( int t = 0; t < 3; t++ ){
							xpert = 3 * ( p < 2 ? atomlist[p] : p - 2 ) + t;
							for ( int q = p; q < 2 + natoms; q++ ) for ( int s = ((q==p)?t:0); s < 3; s++, ptqs++ ){
								ypert = 3 * ( q < 2 ? atomlist[q] : q - 2 ) + s;
								hessian(xpert, ypert) += ( (xpert==ypert && p!=q && (p<2 || q<2)) ? 2 : 1 ) * tmp * buf_vec[ptqs][f12];
							}
						}
						else for ( int p = 0, ptqs = 0; p < 2; p++ ) for ( int t = 0; t < 3; t++ ){
							xpert = 3 * atomlist[p] + t;
							for ( int q = p; q < 2; q++ ) for ( int s = ((q==p)?t:0); s < 3; s++, ptqs++ ){
								ypert = 3 * atomlist[q] + s;
								hessian(xpert, ypert) += tmp * buf_vec[ptqs][f12];
							}
						}
					}
				}
			}
		}
	}
	libint2::finalize();
	std::printf("%s::contractHess: %.6f s\n", typeid(*this).name(), __duration__(start, __now__));
	hessian = ( hessian + hessian.transpose() - (Eigen::MatrixXd)hessian.diagonal().asDiagonal() ).eval();
	Eigen::Tensor<double, 4> result(3, natoms, 3, natoms);
	std::memcpy(result.data(), hessian.data(), 8 * 3 * natoms * 3 * natoms);
	return result;
}

Overlap::Overlap(std::vector<libmwfn::Center>& centers) : Int2C1E(centers){
	op = libint2::Operator::overlap;
	geom_dependent = false;
	dim = 1;
}

Kinetic::Kinetic(std::vector<libmwfn::Center>& centers) : Int2C1E(centers){
	op = libint2::Operator::kinetic;
	geom_dependent = 0;
	dim = 1;
}

Nuclear::Nuclear(std::vector<libmwfn::Center>& centers) : Int2C1E(centers){
	op = libint2::Operator::nuclear;
	geom_dependent = 1;
	dim = 1;

	for ( libmwfn::Center& center : centers ){
		libint2charges.emplace_back(
			center.Nuclear_charge,
			std::array<double, 3>{
				center.Coordinates[0],
				center.Coordinates[1],
				center.Coordinates[2]
			}
		);
	}
}

void Nuclear::setParams(libint2::Engine& engine) const{
	engine.set_params(libint2charges);
};

SAP::SAP(std::vector<libmwfn::Center>& centers) : Int2C1E(centers){
	op = libint2::Operator::q_gau;
	geom_dependent = 1;
	dim = 1;

	for ( libmwfn::Center& center : centers ){
		sap_atomic_numbers.push_back(center.Index);
		libint2charges.emplace_back(
			center.Nuclear_charge,
			std::array<double, 3>{
				center.Coordinates[0],
				center.Coordinates[1],
				center.Coordinates[2]
			}
		);
	}
};

void SAP::setParams(libint2::Engine& engine) const{
	std::vector<libint2::Atom> atoms = {};
	atoms.reserve(libint2charges.size());
	for ( std::size_t i = 0; i < libint2charges.size(); i++ ){
		atoms.emplace_back(
			sap_atomic_numbers[i],
			libint2charges[i].second[0],
			libint2charges[i].second[1],
			libint2charges[i].second[2]
		);
	}
	const auto data_sap = libint2::make_q_gau_data(
		libint2::NuclearModel::PointCharge,
		atoms,
		"sap_grasp_large"
	);
	engine.set_params(std::make_tuple(data_sap, libint2charges));
};

Coulomb::Coulomb(std::vector<libmwfn::Center>& centers) : Int2C1E(centers){
	op = libint2::Operator::coulomb;
	geom_dependent = 0;
	dim = 1;
}
GridNuclear::GridNuclear(std::vector<libmwfn::Center>& centers) : Int2C1E(centers){
	op = libint2::Operator::nuclear;
	geom_dependent = 0; dim = 1;
}

void GridNuclear::setParams(libint2::Engine& engine) const{
    const std::vector<std::pair<double, std::array<double, 3>>> libint2charges = { {
		1, std::to_array(grid)
	} };
	engine.set_params(libint2charges);
}