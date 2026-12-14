#include <vector>
#include <Maniverse/Manifold/Manifold.h>

#include "../main.h"

#include "SelfConsistentField.h"
#include "AugmentedRoothaanHall.h"
#include "Objective.h"

namespace HartreeFockKohnSham{

ObjBase::ObjBase(SCF* scf): scf(scf){
	Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(scf->int2c1e->Overlap);
	Ssqrt = es.operatorSqrt();
	Ssqrtinv = es.operatorInverseSqrt();
	Hcore = scf->int2c1e->Kinetic + scf->int2c1e->Nuclear;
	nbasis = Ssqrt.rows();
	for ( int type = 0; type < 3; type++ ){
		Cs.push_back(Eigen::MatrixXd::Zero(nbasis, scf->Norbs[type]));
		Gradients.push_back(Eigen::MatrixXd::Zero(nbasis, scf->Norbs[type]));
		Ds.push_back(Eigen::MatrixXd::Zero(0, 0));
		Fs.push_back(Eigen::MatrixXd::Zero(0, 0));
		Ccanos.push_back(Eigen::MatrixXd::Zero(nbasis, scf->Norbs[type]));
		Ccano_virs.push_back(Eigen::MatrixXd::Zero(nbasis, 0));
		epss.push_back(Eigen::VectorXd::Zero(scf->Norbs[type]));
		eps_virs.push_back(Eigen::VectorXd::Zero(0));
	}
};

void ObjBase::Calculate(std::vector<Eigen::MatrixXd> C_s, std::vector<int> derivatives){
	Cs = scf->decouple(C_s);
	if ( std::count(derivatives.begin(), derivatives.end(), 0) ){
		for ( int type = 0; type < 3; type++ ){
			if ( scf->Norbs[type] ) Ds[type] = Cs[type] * Cs[type].transpose();
			else Ds[type] = Eigen::MatrixXd::Zero(0, 0);
		}
		Value = 0;
		const auto [J, Kd, Ka, Kb] = scf->int4c2e->ContractInts(Ds[0], Ds[1], Ds[2], nthreads, 1);
		if ( scf->twodettype == 0 ){
			for ( int type = 0; type < 3; type++ ) if ( scf->Norbs[type] ){
				const Eigen::MatrixXd Fhf = (
					type == 0 ? ( Hcore + J - Kd - 0.5 * Ka - 0.5 * Kb ).eval() :
					type == 1 ? ( Hcore + J - Kd - Ka + scf->Coupling * Kb ).eval() :
					/* type == 2 ? */ ( Hcore + J - Kd - Kb + scf->Coupling * Ka ).eval()
				);
				Value += 0.5 * Occ[type] * Ds[type].cwiseProduct( Hcore + Fhf ).sum();
				Fs[type] = Fhf;
			}
			if ( scf->xc ){
				std::vector<Eigen::MatrixXd> Dab(2, Eigen::MatrixXd::Zero(nbasis, nbasis));
				for ( int type = 0; type < 3; type++ ) if ( scf->Norbs[type] ){
					if ( type == 0 || type == 1 ) Dab[0] += Ds[type];
					if ( type == 0 || type == 2 ) Dab[1] += Ds[type];
				}
				if ( scf->Norbs[0] && !scf->Norbs[1] && !scf->Norbs[2] ) Dab = { 2 * Dab[0] };
				scf->grid.getDensity(Dab);
				scf->xc.Evaluate("ev", scf->grid);
				Value += scf->grid.getEnergy();
			}
		}else{
			const std::vector<Eigen::MatrixXd> FhfMs = {
				Hcore + J - Kd - 0.5 * ( Ka + Kb ),
				Hcore + J - Kd - Ka, // + Kb * lambda ?
				Hcore + J - Kd - Kb  // + Ka * lambda ?
			};
			const std::vector<Eigen::MatrixXd> FhfTs = {
				Hcore + J - Kd - 0.5 * ( Ka + Kb ),
				Hcore + J - Kd - Ka - Kb,
				Hcore + J - Kd - Ka - Kb
			};
			for ( int type = 0; type < 3; type++ ){
				Fs[type] = 2 * FhfMs[type] - FhfTs[type];
				Value += 0.5 * Occ[type] * Ds[type].cwiseProduct( Hcore + Fs[type] ).sum();
			}
			if (scf->xc){
				if ( scf->twodettype == 1 ){
					scf->grid.getDensity({ Ds[0] + Ds[1], Ds[0] + Ds[2] });
					scf->grid2.getDensity({ Ds[0] + Ds[1] + Ds[2], Ds[0] });
					scf->xc.Evaluate("ev", scf->grid);
					scf->xc.Evaluate("ev", scf->grid2);
					Value += 2 * scf->grid.getEnergy() - scf->grid2.getEnergy();
				}else{
					scf->grid.getDensity({ 2 * Ds[0] + Ds[1] + Ds[2] });
					scf->xc.Evaluate("ev", scf->grid);
					Value += scf->grid.getEnergy();
				}
			}
		}
	}

	if ( std::count(derivatives.begin(), derivatives.end(), 1) ){
		// Gradient
		if ( scf->twodettype == 0 && scf->xc ){
			const std::vector<Eigen::MatrixXd> Fxcab = scf->grid.getFock();
			if ( scf->Norbs[0] && !scf->Norbs[1] && !scf->Norbs[2] ){
				Fs[0] += Fxcab[0];
			}else for ( int type = 0; type < 3; type++ ) if ( scf->Norbs[type] ){
				Fs[type] += (
					type == 0 ? ( ( Fxcab[0] + Fxcab[1] ) / 2 ).eval() :
					type == 1 ? Fxcab[0] :
					/* type == 2 ? */ Fxcab[1]
				);
			}
		}else if ( scf->twodettype == 1 && scf->xc ){
			std::vector<Eigen::MatrixXd> GxcMs = scf->grid.getFock();
			GxcMs = {
				0.5 * ( GxcMs[0] + GxcMs[1] ),
				GxcMs[0],
				GxcMs[1]
			};
			std::vector<Eigen::MatrixXd> GxcTs = scf->grid2.getFock();
			GxcTs = {
				0.5 * ( GxcTs[0] + GxcTs[1] ),
				GxcTs[0],
				GxcTs[0]
			};
			for ( int type = 0; type < 3; type++ ){
				Fs[type] += 2 * GxcMs[type] - GxcTs[type];
			}
		}else if ( scf->twodettype == 2 && scf->xc ){
			const Eigen::MatrixXd Gxc = scf->grid.getFock()[0];
			for ( int type = 0; type < 3; type++ ){
				Fs[type] += Gxc;
			}
		}
		for ( int type = 0; type < 3; type++ ) if ( scf->Norbs[type] ){
			Gradients[type] = 2 * Occ[type] * Fs[type] * Cs[type];
		}
		Gradient = scf->couple(Gradients);

		// Preconditioner
		Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es;
	    if ( scf->mwfn.Wfntype == 0 ){
			const int Np = scf->Norbs[0]; const int Na = scf->Norbs[1]; const int Nb = scf->Norbs[2];
			const int Nv = nbasis - Np - Na - Nb;
			for ( int type = 0; type < 3; type++ ) if ( scf->Norbs[type] ){
				const Eigen::MatrixXd& Ct = Cs[type];
				const Eigen::MatrixXd Ft = Ct.transpose() * Fs[type] * Ct;
				es.compute(Ft);
				Ccanos[type] = Ct * es.eigenvectors();
				epss[type] = es.eigenvalues();
			}
			Eigen::MatrixXd Ccano(nbasis, nbasis);
			Ccano.leftCols(Np + Na + Nb) = scf->couple(Ccanos)[0];
			{
				Eigen::HouseholderQR<Eigen::MatrixXd> qr(Ssqrt * Ccano);
				const Eigen::MatrixXd C_perp = (Ssqrtinv * qr.householderQ()).rightCols(Nv);
				const Eigen::MatrixXd Fv = C_perp.transpose() * Fs[0] * C_perp;
				es.compute(Fv);
				Ccano_virs[0] = C_perp * es.eigenvectors();
				Ccano.rightCols(Nv) = Ccano_virs[0];
				eps_virs[0] = es.eigenvalues();
			}
			std::vector<Eigen::VectorXd> Fmodiags(4, Eigen::VectorXd::Zero(nbasis));
			for ( int type = 0; type < 3; type++ ) if ( scf->Norbs[type] ){
				Fmodiags[type] = ( Ccano.transpose() * Fs[type] * Ccano ).diagonal();
			}
			Eigen::MatrixXd A = Eigen::MatrixXd::Zero(nbasis, nbasis);
			for ( int i = 0; i < nbasis; i++ ){
				int I = 0; int Iscale = 4;
				if ( i < Np ){ I = 0; Iscale = 4; }
				else if ( i < Np + Na ){ I = 1; Iscale = 2; }
				else if ( i < Np + Na + Nb ) { I = 2; Iscale = 2; }
				else { I = 3; Iscale = 0; };
				for ( int j = 0; j < nbasis; j++ ){
					int J = 0; int Jscale = 4;
					if ( j < Np ){ J = 0; Jscale = 4; }
					else if ( j < Np + Na ){ J = 1; Jscale = 2; }
					else if ( j < Np + Na + Nb ){ J = 2; Jscale = 2; }
					else{ J = 3; Jscale = 0; }
					if ( I == J ) continue;
					const double FIi = Fmodiags[I](i) * Iscale;
					const double FIj = Fmodiags[I](j) * Iscale;
					const double FJi = Fmodiags[J](i) * Jscale;
					const double FJj = Fmodiags[J](j) * Jscale;
					A(i, j) = std::abs(FIj + FJi - FIi - FJj);
					if ( A(i, j) < 0.1 ) A(i, j) = 0.1;
				}
			}
			Ks = { A.topLeftCorner(Np + Na + Nb, Np + Na + Nb) };
			Ls = { A.bottomLeftCorner(Nv, Np + Na + Nb) };
		}else{
			Ls.resize(3);
			for ( int type = 1; type < 3; type++ ){
				epss[type].resize(nbasis);

				const Eigen::MatrixXd Focc = Cs[type].transpose() * Fs[type] * Cs[type];
				es.compute(Focc);
				Ccanos[type] = Cs[type] * es.eigenvectors();
				epss[type] = es.eigenvalues();

				Eigen::HouseholderQR<Eigen::MatrixXd> qr(Ssqrt * Cs[type]);
				const Eigen::MatrixXd Call = Ssqrtinv * qr.householderQ();
				const Eigen::MatrixXd C_perp = Call.rightCols(nbasis - scf->Norbs[type]);

				const Eigen::MatrixXd Fvir = C_perp.transpose() * Fs[type] * C_perp;
				es.compute(Fvir);
				Ccano_virs[type] = C_perp * es.eigenvectors();
				eps_virs[type] = es.eigenvalues();

				Eigen::MatrixXd A = Eigen::MatrixXd::Zero(nbasis, nbasis);
				Eigen::VectorXd eps(nbasis); eps << epss[type], eps_virs[type];
				for ( int o = 0; o < scf->Norbs[type]; o++ ){
					for ( int v = scf->Norbs[type]; v < nbasis; v++ ){
						A(o, v) = A(v, o) = 2 * std::abs( eps(v) - eps(o) );
						if ( A(o, v) < 0.1 ) A(o, v) = A(v, o) = 0.1;
					}
				}
				Ls[type] = A.bottomLeftCorner(nbasis - scf->Norbs[type], scf->Norbs[type]);
			}
		}
	}
}

static std::function<double (double)> SafeInverse = [](double x){
	return x == 0 ? 0 : 1. / x;
};

void ObjLBFGS::Calculate(std::vector<Eigen::MatrixXd> Cs_, std::vector<int> derivatives){
    ObjBase::Calculate(Cs_, derivatives);
	if ( std::count(derivatives.begin(), derivatives.end(), 1) ){
		Ksqrts.clear(); Ksqrtinvs.clear();
		for ( Eigen::MatrixXd& K : Ks ){
			Ksqrts.push_back( K.cwiseSqrt() );
			Ksqrtinvs.push_back( K.cwiseSqrt().unaryExpr(SafeInverse) );
		}
		Lsqrts.clear(); Lsqrtinvs.clear();
		for ( Eigen::MatrixXd& L : Ls ){
			Lsqrts.push_back( L.cwiseSqrt() );
			Lsqrtinvs.push_back( L.cwiseSqrt().unaryExpr(SafeInverse) );
		}
	}
}

void ObjNewtonBase::Calculate(std::vector<Eigen::MatrixXd> Cs_, std::vector<int> derivatives){
	ObjBase::Calculate(Cs_, derivatives);
	if ( std::count(derivatives.begin(), derivatives.end(), 1) ){
		Kinvs.clear();
		for ( Eigen::MatrixXd& K : Ks ) Kinvs.push_back( K.unaryExpr(SafeInverse) );
		Linvs.clear();
		for ( Eigen::MatrixXd& L : Ls ) Linvs.push_back( L.unaryExpr(SafeInverse) );
	}
}

std::vector<Eigen::MatrixXd> ObjNewtonBase::Hessian(std::vector<Eigen::MatrixXd> dCs_) const{
	const std::vector<Eigen::MatrixXd> dCs = scf->decouple(dCs_);
	std::vector<Eigen::MatrixXd> dDs(3, Eigen::MatrixXd::Zero(0, 0));
	for ( int type = 0; type < 3; type++ ) if ( scf->Norbs[type] ){
		dDs[type] = Cs[type] * dCs[type].transpose();
		dDs[type] += dDs[type].transpose().eval();
	}

	const std::vector<Eigen::MatrixXd> HdDs = DensityHessian(dDs);

	std::vector<Eigen::MatrixXd> HdCs = dCs;
	for ( int type = 0; type < 3; type++ ) if ( scf->Norbs[type] ){
		HdCs[type] = 2 * Occ[type] * ( HdDs[type] * Cs[type] + Fs[type] * dCs[type] );
	}
	return scf->couple(HdCs);
}

void ObjNewton::Calculate(std::vector<Eigen::MatrixXd> Cs_, std::vector<int> derivatives){
	ObjNewtonBase::Calculate(Cs_, derivatives);
	if ( std::count(derivatives.begin(), derivatives.end(), 2) && scf->xc ){
		scf->xc.Evaluate("f", scf->grid);
		if ( scf->twodettype == 1 ) scf->xc.Evaluate("f", scf->grid2);
	}
}

std::vector<Eigen::MatrixXd> ObjNewton::DensityHessian(std::vector<Eigen::MatrixXd> dDs) const{
	const auto [J, Kd, Ka, Kb] = scf->int4c2e->ContractInts(dDs[0], dDs[1], dDs[2], nthreads, 0);
	std::vector<Eigen::MatrixXd> dFs(3, Eigen::MatrixXd::Zero(nbasis, nbasis));
	if ( scf->twodettype == 0 ){
		for ( int type = 0; type < 3; type++ ) if ( scf->Norbs[type] ){
			dFs[type] =
				type == 0 ? ( J - Kd - 0.5 * Ka - 0.5 * Kb ).eval() :
				type == 1 ? ( J - Kd - Ka + scf->Coupling * Kb ).eval() :
				/* type == 2 ? */ ( J - Kd - Kb + scf->Coupling * Ka ).eval();
		}
	}else{
		const std::vector<Eigen::MatrixXd> dFhfMs = {
			J - Kd - 0.5 * ( Ka + Kb ),
			J - Kd - Ka,
			J - Kd - Kb
		};
		const std::vector<Eigen::MatrixXd> dFhfTs = {
			J - Kd - 0.5 * ( Ka + Kb ),
			J - Kd - Ka - Kb,
			J - Kd - Ka - Kb
		};
		for ( int type = 0; type < 3; type++ ){
			dFs[type] = 2 * dFhfMs[type] - dFhfTs[type];
		}
	}

	if (scf->xc){
		if ( scf->twodettype == 0 ){
			std::vector<std::vector<Eigen::MatrixXd>> dDab(2, {Eigen::MatrixXd::Zero(nbasis, nbasis)});
			for ( int type = 0; type < 3; type++ ) if ( scf->Norbs[type] ){
				if ( type == 0 || type == 1 ) dDab[0][0] += dDs[type];
				if ( type == 0 || type == 2 ) dDab[1][0] += dDs[type];
			}
			if ( scf->Norbs[0] && !scf->Norbs[1] && !scf->Norbs[2] ) dDab = {{ 2 * dDab[0][0] }};
			scf->grid.getDensityU(dDab);
			const std::vector<std::vector<Eigen::MatrixXd>> dFxcab = scf->grid.template getFockU<u_t>();
			if ( scf->Norbs[0] && !scf->Norbs[1] && !scf->Norbs[2] ){
				dFs[0] += dFxcab[0][0];
			}else for ( int type = 0; type < 3; type++ ) if ( scf->Norbs[type] ){
				dFs[type] +=
					type == 0 ? ( ( dFxcab[0][0] + dFxcab[1][0] ) / 2 ).eval() :
					type == 1 ? dFxcab[0][0] :
					/* type == 2 ? */ dFxcab[1][0];
			}
		}else if ( scf->twodettype == 1 ){
			scf->grid.getDensityU({
				{ dDs[0] + dDs[1] },
				{ dDs[0] + dDs[2] }
			});
			const std::vector<std::vector<Eigen::MatrixXd>> dFxcMs = scf->grid.template getFockU<u_t>();
			scf->grid2.getDensityU({
				{ dDs[0] + dDs[1] + dDs[2] },
				{ dDs[0] }
			});
			const std::vector<std::vector<Eigen::MatrixXd>> dFxcTs = scf->grid2.template getFockU<u_t>();
			const std::vector<Eigen::MatrixXd> dGxcMs = {
				0.5 * ( dFxcMs[0][0] + dFxcMs[1][0] ),
				dFxcMs[0][0],
				dFxcMs[1][0]
			};
			const std::vector<Eigen::MatrixXd> dGxcTs = {
				0.5 * ( dFxcTs[0][0] + dFxcTs[1][0] ),
				dFxcTs[0][0],
				dFxcTs[0][0]
			};
			for ( int type = 0; type < 3; type++ ){
				dFs[type] += 2 * dGxcMs[type] - dGxcTs[type];
			}
		}else{
			scf->grid.getDensityU({
				{ 2 * dDs[0] + dDs[1] + dDs[2] }
			});
			const Eigen::MatrixXd dGxc = scf->grid.template getFockU<u_t>()[0][0];
			for ( int type = 0; type < 3; type++ ){
				dFs[type] += dGxc;
			}
		}
	}
	return dFs;
}

void ObjARH::Calculate(std::vector<Eigen::MatrixXd> Cs_, std::vector<int> derivatives){
	ObjNewtonBase::Calculate(Cs_, derivatives);
	if ( std::count(derivatives.begin(), derivatives.end(), 1) ){
		const int ntypes = ( scf->Norbs[0] > 0 ) + ( scf->Norbs[1] > 0 ) + ( scf->Norbs[2] > 0 );
		Eigen::MatrixXd Dprime = Eigen::MatrixXd::Zero(nbasis, nbasis * ntypes);
		Eigen::MatrixXd Fprime = Eigen::MatrixXd::Zero(nbasis, nbasis * ntypes);
		for ( int type = 0, itype = 0; type < 3; type++ ) if ( scf->Norbs[type] ){
			Dprime.middleCols(itype * nbasis, nbasis) = Ssqrt * Ds[type] * Ssqrt;
			Fprime.middleCols(itype * nbasis, nbasis) = Ssqrtinv * Fs[type] * Ssqrtinv;
			itype++;
		}
		arh.Append(Dprime, Fprime);
	}
}

std::vector<Eigen::MatrixXd> ObjARH::DensityHessian(std::vector<Eigen::MatrixXd> dDs) const{
	const int ntypes = ( scf->Norbs[0] > 0 ) + ( scf->Norbs[1] > 0 ) + ( scf->Norbs[2] > 0 );
	Eigen::MatrixXd dDprime = Eigen::MatrixXd::Zero(nbasis, nbasis * ntypes);
	for ( int type = 0, itype = 0; type < 3; type++ ) if ( scf->Norbs[type] ){
		dDprime.middleCols((itype++) * nbasis, nbasis) = Ssqrt * dDs[type] * Ssqrt;
	}
	const Eigen::MatrixXd dFprime = arh.Hessian(dDprime);
	std::vector<Eigen::MatrixXd> dFs = dDs;
	for ( int type = 0, itype = 0; type < 3; type++ ) if ( scf->Norbs[type] ){
		dFs[type] = Ssqrt * dFprime.middleCols((itype++) * nbasis, nbasis) * Ssqrt;
	}
	return dFs;
}

} // namespace HartreeFockKohnSham