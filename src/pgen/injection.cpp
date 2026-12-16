//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file injection.cpp
//! \brief TDE stream injection near the self-intersection point, with TR13 gravity,
//! a hydrostatic atmosphere, excision at r < r_in and a user AMR criterion.
//! Units: G = M_BH = c = 1.  Setup and port notes: docs/physics.md, docs/port.md.

#include <math.h>

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "mesh/mesh_refinement.hpp"
#include "coordinates/cell_locations.hpp"
#include "outputs/outputs.hpp"
#include "eos/eos.hpp"
#include "hydro/hydro.hpp"
#include "pgen/pgen.hpp"
#include "units/units.hpp"
#include "injection.hpp"

namespace {

struct InjectionParams {
  Real r_in;
  Real rho_atm, r_atm, bern;
  Real rho_exc, eint_exc;  // atmosphere state at r_in
  Real vceil, cs_ceil;     // 0 = off
};
InjectionParams params;
ParameterInput *ppin = nullptr;
Real stage1_weight = 1.0;  // share of an rk2 stage-1 state that survives the step

struct RefBox {
  Real x1min, x1max, x2min, x2max, x3min, x3max;
  int level;
};
std::vector<RefBox> smr_boxes;
int amr_level;
Real amr_rho_min, amr_entropy_fac;

constexpr int kNStreams = 2;  // 0 = inbound, 1 = outbound
struct Stream {
  Real x, y;      // cylinder centre (z = 0)
  Real vx, vy;
  Real nx, ny;    // cylinder axis, along w = v - u (u = site velocity)
  Real h;
  Real q;         // mdot / V_cyl
  Real rho_s;
  Real espec;
  Real mdot;
};
struct Streams {
  Stream s[kNStreams];
  bool on;
  Real xc, yc;    // self-intersection point
};
Streams streams;
Real stream_h, stream_erad, dx_fine;

// Refinement boxes around the injection cylinders and the SI point, with look-ahead.
Real inj_lead, inj_pad, si_pad, tinj;
bool inj_box_on, si_box_on;
RefBox inj_box[kNStreams];
RefBox si_box;

std::map<std::string, std::vector<Real>> inj_table;

int last_cycle = -1;

// Ledgers.  M_inj is booked up to t_ledger; M_exc and M_cap are rank-local since the last
// history output, plus a global total.
Real m_inj_total = 0.0, t_ledger = 0.0;
Real exc_mass_local = 0.0, exc_mass_total = 0.0;
Real cap_mass_local = 0.0, cap_mass_total = 0.0;

KOKKOS_INLINE_FUNCTION
bool InStream(const Stream &s, Real x, Real y, Real z) {
  const Real dx = x - s.x, dy = y - s.y;
  const Real along = dx*s.nx + dy*s.ny;
  const Real perp2 = dx*dx + dy*dy + z*z - along*along;
  return fabs(along) <= 0.5*s.h && perp2 <= s.h*s.h;
}

// The last '#' line before the data holds the column names.
void ReadInjectionTable(const std::string &fname) {
  std::ifstream f(fname);
  if (!f) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "Cannot open injection table '" << fname << "'" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  std::vector<std::string> names;
  inj_table.clear();
  std::string line;
  while (std::getline(f, line)) {
    if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
    std::istringstream ss(line);
    if (line[line.find_first_not_of(" \t")] == '#') {
      names.clear();
      std::string tok;
      ss >> tok;
      while (ss >> tok) names.push_back(tok);
      continue;
    }
    for (const auto &nm : names) {
      Real v;
      ss >> v;
      inj_table[nm].push_back(v);
    }
  }
}

void TableRow(Real t, int &i, Real &w) {
  const std::vector<Real> &tt = inj_table.at("t");
  const int nrow = static_cast<int>(tt.size());
  i = static_cast<int>(std::upper_bound(tt.begin(), tt.end(), t) - tt.begin()) - 1;
  i = std::min(std::max(i, 0), nrow - 2);
  w = std::min(std::max((t - tt[i])/(tt[i+1] - tt[i]), 0.0), 1.0);
}

Real TableVal(const std::string &name, int i, Real w) {
  const std::vector<Real> &c = inj_table.at(name);
  return (1.0 - w)*c[i] + w*c[i+1];
}

// State from the row at or before t.
bool TableOn(Real t) {
  int i;
  Real w;
  TableRow(t, i, w);
  return inj_table.at("state")[(t >= inj_table.at("t")[i+1]) ? i+1 : i] > 0.5;
}

void UpdateStreams(const RegionSize &mesh_size, Real t) {
  int i;
  Real w;
  TableRow(t, i, w);
  auto val = [&](const std::string &name) { return TableVal(name, i, w); };
  streams.on = TableOn(t);
  streams.xc = val("xc");
  streams.yc = val("yc");

  const char *suffix[kNStreams] = {"_in", "_out"};
  for (int ns = 0; ns < kNStreams; ++ns) {
    const std::string sf = suffix[ns];
    Stream &s = streams.s[ns];
    s.x = val("x" + sf);
    s.y = val("y" + sf);
    s.vx = val("vx" + sf);
    s.vy = val("vy" + sf);
    s.mdot = val("mdot" + sf);
    s.h = stream_h;

    const std::vector<Real> &tt = inj_table.at("t");
    const std::vector<Real> &tx = inj_table.at("x" + sf), &ty = inj_table.at("y" + sf);
    const Real dt_row = tt[i+1] - tt[i];
    const Real wx = s.vx - (tx[i+1] - tx[i])/dt_row;
    const Real wy = s.vy - (ty[i+1] - ty[i])/dt_row;
    const Real wmag = sqrt(wx*wx + wy*wy);
    s.nx = wx/wmag;
    s.ny = wy/wmag;
    s.rho_s = s.mdot/(M_PI*s.h*s.h*wmag);
    s.espec = stream_erad/s.rho_s;

    // Cylinder volume counted on the global amr_level lattice, so exactly mdot is injected.
    const Real rad = sqrt(1.25)*s.h;
    const Real cx[3] = {s.x, s.y, 0.0};
    const Real xmin[3] = {mesh_size.x1min, mesh_size.x2min, mesh_size.x3min};
    int lo[3], hi[3];
    for (int d = 0; d < 3; ++d) {
      lo[d] = static_cast<int>(floor((cx[d] - rad - xmin[d])/dx_fine));
      hi[d] = static_cast<int>(ceil((cx[d] + rad - xmin[d])/dx_fine));
    }
    int ncell = 0;
    for (int k = lo[2]; k <= hi[2]; ++k) {
      const Real z = xmin[2] + (k + 0.5)*dx_fine;
      for (int j = lo[1]; j <= hi[1]; ++j) {
        const Real y = xmin[1] + (j + 0.5)*dx_fine;
        for (int ii = lo[0]; ii <= hi[0]; ++ii) {
          const Real x = xmin[0] + (ii + 0.5)*dx_fine;
          if (InStream(s, x, y, z)) ++ncell;
        }
      }
    }
    s.q = s.mdot/(ncell*dx_fine*dx_fine*dx_fine);
  }

  // Boxes span the sites at t and t + inj_lead.
  const Real t_ahead = t + inj_lead;
  inj_box_on = streams.on || TableOn(t_ahead);
  int ia;
  Real wa;
  TableRow(t_ahead, ia, wa);
  const Real rad = sqrt(1.25)*stream_h;
  for (int ns = 0; ns < kNStreams; ++ns) {
    const std::string sf = suffix[ns];
    const Stream &s = streams.s[ns];
    const Real xa = TableVal("x" + sf, ia, wa), ya = TableVal("y" + sf, ia, wa);
    RefBox &b = inj_box[ns];
    b.x1min = std::min(s.x, xa) - rad - inj_pad;
    b.x1max = std::max(s.x, xa) + rad + inj_pad;
    b.x2min = std::min(s.y, ya) - rad - inj_pad;
    b.x2max = std::max(s.y, ya) + rad + inj_pad;
    b.x3min = -rad;
    b.x3max = rad;
    b.level = amr_level;
  }
  const Real xca = TableVal("xc", ia, wa), yca = TableVal("yc", ia, wa);
  si_box = {std::min(streams.xc, xca) - si_pad, std::max(streams.xc, xca) + si_pad,
            std::min(streams.yc, yca) - si_pad, std::max(streams.yc, yca) + si_pad,
            -si_pad, si_pad, amr_level};
  si_box_on = inj_box_on || TableOn(t - tinj);
}

void InjectionSources(Mesh *pm, const Real bdt);
void CycleStart(Mesh *pm);
void ExcisionAndCeilings(Mesh *pm, const Real bdt);
void InjectionRefinement(MeshBlockPack *pmbp);
void InjectionHistory(HistoryData *pdata, Mesh *pm);

// Polytrope with Bernoulli constant bern in the static TR13 potential, frozen inside r_in.
KOKKOS_INLINE_FUNCTION
Real AtmosphereDensity(Real r, Real r_in, Real rho_atm, Real h_atm, Real bern, Real n) {
  const Real r_eff = fmax(r, r_in);
  return rho_atm*pow((bern - TR13StaticPot(r_eff))/h_atm, n);
}

}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  ppin = pin;

  params.r_in = pin->GetReal("problem", "r_in");
  params.rho_atm = pin->GetReal("problem", "rho_atm");
  params.r_atm = pin->GetReal("problem", "r_atm");
  params.bern = pin->GetOrAddReal("problem", "bern", 0.0);
  params.vceil = pin->GetOrAddReal("problem", "vceil", 0.0);
  params.cs_ceil = pin->GetOrAddReal("problem", "cs_ceil", 0.0);
  stage1_weight = (pin->GetOrAddString("time", "integrator", "rk2") == "rk2") ? 0.5 : 1.0;

  amr_level = pin->GetInteger("problem", "amr_level");
  amr_rho_min = pin->GetReal("problem", "amr_rho_min");
  amr_entropy_fac = pin->GetReal("problem", "amr_entropy_fac");
  inj_lead = pin->GetOrAddReal("problem", "inj_lead", 1500.0);
  inj_pad = pin->GetOrAddReal("problem", "inj_pad", 2.0);
  si_pad = pin->GetOrAddReal("problem", "si_pad", 16.0);
  tinj = pin->GetReal("problem", "tinj");

  // Under AMR, refined regions only build the initial mesh: keep them as minimum levels.
  smr_boxes.clear();
  for (auto &b : pin->block) {
    if (b.block_name.compare(0, 14, "refined_region") != 0) continue;
    const std::string &n = b.block_name;
    if (pin->GetOrAddBoolean(n, "initial_only", false)) continue;
    smr_boxes.push_back({pin->GetReal(n, "x1min"), pin->GetReal(n, "x1max"),
                         pin->GetReal(n, "x2min"), pin->GetReal(n, "x2max"),
                         pin->GetReal(n, "x3min"), pin->GetReal(n, "x3max"),
                         pin->GetInteger(n, "level")});
  }
  if (pmy_mesh_->adaptive) user_ref_func = InjectionRefinement;

  const Real gamma = pmbp->phydro->peos->eos_data.gamma;
  const Real gm1 = gamma - 1.0;
  const Real n = 1.0/gm1;
  const Real r_in = params.r_in;
  const Real rho_atm = params.rho_atm;
  const Real bern = params.bern;
  const Real h_atm = bern - TR13StaticPot(params.r_atm);
  const Real kappa = h_atm*gm1/gamma/pow(rho_atm, gm1);
  params.rho_exc = AtmosphereDensity(r_in, r_in, rho_atm, h_atm, bern, n);
  params.eint_exc = kappa*pow(params.rho_exc, gamma)/gm1;

  auto &indcs = pmy_mesh_->mb_indcs;
  const int is = indcs.is, ie = indcs.ie;
  const int js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  auto &size = pmbp->pmb->mb_size;
  stream_h = pin->GetReal("problem", "H");
  stream_erad = units::Units::rad_constant_cgs*pow(pin->GetReal("problem", "temp"), 4)/
                pmbp->punit->pressure_cgs();
  dx_fine = (pmy_mesh_->mesh_size.x1max - pmy_mesh_->mesh_size.x1min)/
            (pmy_mesh_->mesh_indcs.nx1*(1 << amr_level));
  ReadInjectionTable(pin->GetString("problem", "inj_file"));
  UpdateStreams(pmy_mesh_->mesh_size, pmy_mesh_->time);
  last_cycle = -1;
  t_ledger = pmy_mesh_->time;
  if (global_variable::my_rank == 0) {
    std::cout << "Injection table: " << inj_table.at("t").size() << " rows, t = "
              << inj_table.at("t").front() << " .. " << inj_table.at("t").back()
              << "; at t = " << pmy_mesh_->time << ": state = " << streams.on
              << ", mdot_in = " << streams.s[0].mdot << ", mdot_out = "
              << streams.s[1].mdot << std::endl;
  }

  user_srcs = true;
  user_srcs_func = InjectionSources;
  user_hist = true;
  user_hist_func = InjectionHistory;

  m_inj_total = restart ? pin->GetOrAddReal("problem", "m_inj", 0.0) : 0.0;
  exc_mass_total = restart ? pin->GetOrAddReal("problem", "m_exc", 0.0) : 0.0;
  cap_mass_total = restart ? pin->GetOrAddReal("problem", "m_cap", 0.0) : 0.0;
  exc_mass_local = 0.0;
  cap_mass_local = 0.0;

  if (restart) return;

  auto &w0 = pmbp->phydro->w0;
  par_for("pgen_injection_atm", DevExeSpace(), 0, (pmbp->nmb_thispack-1),
          ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    const Real x = CellCenterX(i-is, indcs.nx1, size.d_view(m).x1min,
                               size.d_view(m).x1max);
    const Real y = CellCenterX(j-js, indcs.nx2, size.d_view(m).x2min,
                               size.d_view(m).x2max);
    const Real z = CellCenterX(k-ks, indcs.nx3, size.d_view(m).x3min,
                               size.d_view(m).x3max);
    const Real r = sqrt(x*x + y*y + z*z);
    const Real rho = AtmosphereDensity(r, r_in, rho_atm, h_atm, bern, n);
    w0(m,IDN,k,j,i) = rho;
    w0(m,IVX,k,j,i) = 0.0;
    w0(m,IVY,k,j,i) = 0.0;
    w0(m,IVZ,k,j,i) = 0.0;
    w0(m,IEN,k,j,i) = kappa*pow(rho, gamma)/gm1;
  });

  pmbp->phydro->peos->PrimToCons(w0, pmbp->phydro->u0, is, ie, js, je, ks, ke);
}

namespace {

//----------------------------------------------------------------------------------------
//! \fn InjectionSources
//! \brief Called once per RK stage, after the RK update: TR13 gravity, stream injection,
//! then excision and ceilings.

void InjectionSources(Mesh *pm, const Real bdt) {
  if (pm->ncycle != last_cycle) {
    last_cycle = pm->ncycle;
    CycleStart(pm);
  }

  MeshBlockPack *pmbp = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  const int is = indcs.is, ie = indcs.ie;
  const int js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb = pmbp->nmb_thispack;
  auto &size = pmbp->pmb->mb_size;

  auto &w0 = pmbp->phydro->w0;
  auto &u0 = pmbp->phydro->u0;
  const Real r_in2 = params.r_in*params.r_in;
  const Streams st = streams;

  par_for("injection_srcs", DevExeSpace(), 0, (nmb-1), ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    const Real x = CellCenterX(i-is, indcs.nx1, size.d_view(m).x1min,
                               size.d_view(m).x1max);
    const Real y = CellCenterX(j-js, indcs.nx2, size.d_view(m).x2min,
                               size.d_view(m).x2max);
    const Real z = CellCenterX(k-ks, indcs.nx3, size.d_view(m).x3min,
                               size.d_view(m).x3max);
    if (x*x + y*y + z*z < r_in2) return;

    // Gravity: energy source rho v.a, since a depends on v.
    const Real rho = w0(m,IDN,k,j,i);
    const Real vx = w0(m,IVX,k,j,i);
    const Real vy = w0(m,IVY,k,j,i);
    const Real vz = w0(m,IVZ,k,j,i);
    Real ax, ay, az;
    TR13Accel(x, y, z, vx, vy, vz, ax, ay, az);
    const Real src = bdt*rho;
    u0(m,IM1,k,j,i) += src*ax;
    u0(m,IM2,k,j,i) += src*ay;
    u0(m,IM3,k,j,i) += src*az;
    u0(m,IEN,k,j,i) += src*(vx*ax + vy*ay + vz*az);

    if (!st.on) return;
    for (int n = 0; n < kNStreams; ++n) {
      const Stream &s = st.s[n];
      if (!InStream(s, x, y, z)) continue;
      const Real dm = bdt*s.q;
      u0(m,IDN,k,j,i) += dm;
      u0(m,IM1,k,j,i) += dm*s.vx;
      u0(m,IM2,k,j,i) += dm*s.vy;
      u0(m,IEN,k,j,i) += dm*(0.5*(s.vx*s.vx + s.vy*s.vy) + s.espec);
    }
  });

  ExcisionAndCeilings(pm, bdt);
}

//----------------------------------------------------------------------------------------
//! \fn CycleStart
//! \brief Books M_inj for the finished cycle and sets the streams for this one.

void CycleStart(Mesh *pm) {
  if (streams.on) {
    m_inj_total += (streams.s[0].mdot + streams.s[1].mdot)*(pm->time - t_ledger);
  }
  t_ledger = pm->time;
  UpdateStreams(pm->mesh_size, pm->time);
}

//----------------------------------------------------------------------------------------
//! \fn ExcisionAndCeilings
//! \brief Resets r < r_in to the atmosphere state at r_in, booking the removed mass (and
//! the part captured ballistically); caps eint and |v| elsewhere.

void ExcisionAndCeilings(Mesh *pm, const Real bdt) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int nx1 = indcs.nx1;
  const int nkji = indcs.nx3*indcs.nx2*nx1, nji = indcs.nx2*nx1;
  const int nmb = pmbp->nmb_thispack;
  auto &size = pmbp->pmb->mb_size;

  auto &u0 = pmbp->phydro->u0;
  const Real rho_exc = params.rho_exc;
  const Real eint_exc = params.eint_exc;
  const Real r_in2 = params.r_in*params.r_in;
  const Real gamma = pmbp->phydro->peos->eos_data.gamma;
  const Real vceil = params.vceil;
  const Real cs_ceil = params.cs_ceil;
  const Real eceil_fac = cs_ceil*cs_ceil/(gamma*(gamma - 1.0));
  const bool ceilings = (vceil > 0.0) || (cs_ceil > 0.0);

  Real removed = 0.0, captured = 0.0;
  Kokkos::parallel_reduce("injection_excision",
      Kokkos::RangePolicy<>(DevExeSpace(), 0, nmb*nkji),
  KOKKOS_LAMBDA(const int idx, Real &sum, Real &sum_cap) {
    const int m = idx/nkji;
    const int k = (idx - m*nkji)/nji;
    const int j = (idx - m*nkji - k*nji)/nx1;
    const int i = idx - m*nkji - k*nji - j*nx1;
    const RegionSize &s = size.d_view(m);
    const Real x = CellCenterX(i, nx1, s.x1min, s.x1max);
    const Real y = CellCenterX(j, indcs.nx2, s.x2min, s.x2max);
    const Real z = CellCenterX(k, indcs.nx3, s.x3min, s.x3max);
    const int kk = k + ks, jj = j + js, ii = i + is;
    const Real d = u0(m,IDN,kk,jj,ii);

    if (x*x + y*y + z*z >= r_in2) {
      if (!ceilings || !(d > 0.0)) return;
      const Real mx = u0(m,IM1,kk,jj,ii);
      const Real my = u0(m,IM2,kk,jj,ii);
      const Real mz = u0(m,IM3,kk,jj,ii);
      const Real ek = 0.5*(mx*mx + my*my + mz*mz)/d;
      Real eint = u0(m,IEN,kk,jj,ii) - ek;
      if (cs_ceil > 0.0 && eint > d*eceil_fac) {
        eint = d*eceil_fac;
        u0(m,IEN,kk,jj,ii) = eint + ek;
      }
      const Real vmag = sqrt(2.0*ek/d);
      if (vceil > 0.0 && vmag > vceil) {
        const Real fac = vceil/vmag;
        u0(m,IM1,kk,jj,ii) = fac*mx;
        u0(m,IM2,kk,jj,ii) = fac*my;
        u0(m,IM3,kk,jj,ii) = fac*mz;
        u0(m,IEN,kk,jj,ii) = eint + 0.5*d*vceil*vceil;
      }
      return;
    }

    const Real dm = (d - rho_exc)*s.dx1*s.dx2*s.dx3;
    sum += dm;
    // r <= 6 always counts as captured (inside every barrier peak).
    const Real r = sqrt(x*x + y*y + z*z);
    bool cap = true;
    if (r > 6.0 && d > 0.0) {
      const Real vx = u0(m,IM1,kk,jj,ii)/d;
      const Real vy = u0(m,IM2,kk,jj,ii)/d;
      const Real vz = u0(m,IM3,kk,jj,ii)/d;
      Real eg, hg;
      TR13Orb(x, y, z, vx, vy, vz, eg, hg);
      cap = (x*vx + y*vy + z*vz < 0.0) && TR13Captured(eg, hg);
    }
    if (cap) sum_cap += dm;
    u0(m,IDN,kk,jj,ii) = rho_exc;
    u0(m,IM1,kk,jj,ii) = 0.0;
    u0(m,IM2,kk,jj,ii) = 0.0;
    u0(m,IM3,kk,jj,ii) = 0.0;
    u0(m,IEN,kk,jj,ii) = eint_exc;
  }, removed, captured);
  // bdt == dt only in rk2 stage 1 (beta = 1).
  const Real weight = (bdt == pm->dt) ? stage1_weight : 1.0;
  exc_mass_local += weight*removed;
  cap_mass_local += weight*captured;
}

//----------------------------------------------------------------------------------------
//! \fn InjectionHistory
//! \brief History columns M_inj, M_exc, mdot_in, mdot_out, inj_on, M_cap.  Also stores
//! the ledgers in <problem> for restarts (the restart output runs after this one).

void InjectionHistory(HistoryData *pdata, Mesh *pm) {
  Real loc[2] = {exc_mass_local, cap_mass_local};
  Real glob[2] = {loc[0], loc[1]};
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(loc, glob, 2, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
  exc_mass_total += glob[0];
  cap_mass_total += glob[1];
  exc_mass_local = 0.0;
  cap_mass_local = 0.0;

  const Real m_inj = m_inj_total + (streams.on ?
      (streams.s[0].mdot + streams.s[1].mdot)*(pm->time - t_ledger) : 0.0);
  ppin->SetReal("problem", "m_inj", m_inj);
  ppin->SetReal("problem", "m_exc", exc_mass_total);
  ppin->SetReal("problem", "m_cap", cap_mass_total);

  // The writer sums over ranks.
  const Real share = 1.0/static_cast<Real>(global_variable::nranks);
  pdata->nhist = 6;
  pdata->label[0] = "M_inj";
  pdata->label[1] = "M_exc";
  pdata->label[2] = "mdot_in";
  pdata->label[3] = "mdot_out";
  pdata->label[4] = "inj_on";
  pdata->label[5] = "M_cap";
  pdata->hdata[0] = share*m_inj;
  pdata->hdata[1] = share*exc_mass_total;
  pdata->hdata[2] = share*streams.s[0].mdot;
  pdata->hdata[3] = share*streams.s[1].mdot;
  pdata->hdata[4] = share*(streams.on ? 1.0 : 0.0);
  pdata->hdata[5] = share*cap_mass_total;
}

//----------------------------------------------------------------------------------------
//! \fn InjectionRefinement
//! \brief Target level per block: the max of the refined regions it overlaps, and
//! amr_level if it holds cold stream gas or overlaps an active injection/SI box.

void InjectionRefinement(MeshBlockPack *pmbp) {
  Mesh *pm = pmbp->pmesh;
  auto &refine_flag = pm->pmr->refine_flag;
  const int mbs = pm->gids_eachrank[global_variable::my_rank];
  const int nmb = pmbp->nmb_thispack;
  auto &indcs = pm->mb_indcs;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int nkji = nx3*nx2*nx1, nji = nx2*nx1;

  // Cold gas: P/rho^gamma below amr_entropy_fac x the larger stream entropy.
  const Real gamma = pmbp->phydro->peos->eos_data.gamma;
  const Real gm1 = gamma - 1.0;
  Real k_stream = 0.0;
  for (int ns = 0; ns < kNStreams; ++ns) {
    k_stream = fmax(k_stream, gm1*stream_erad/pow(streams.s[ns].rho_s, gamma));
  }
  const Real k_max = amr_entropy_fac*k_stream;

  DualArray1D<Real> rho_max("inj_amr_rho_max", nmb);
  auto rmax = rho_max.d_view;
  auto &w0 = pmbp->phydro->w0;
  par_for_outer("inj_amr_rho_max", DevExeSpace(), 0, 0, 0, (nmb-1),
  KOKKOS_LAMBDA(TeamMember_t tmember, const int m) {
    Real team_max = 0.0;
    Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tmember, nkji),
    [&](const int idx, Real &rmx) {
      const int k = idx/nji;
      const int j = (idx - k*nji)/nx1;
      const int i = idx - k*nji - j*nx1;
      const Real rho = w0(m,IDN,k+ks,j+js,i+is);
      const Real p = gm1*w0(m,IEN,k+ks,j+js,i+is);
      if (p < k_max*pow(rho, gamma)) rmx = fmax(rmx, rho);
    }, Kokkos::Max<Real>(team_max));
    Kokkos::single(Kokkos::PerTeam(tmember), [&]() { rmax(m) = team_max; });
  });
  rho_max.template modify<DevExeSpace>();
  rho_max.template sync<HostMemSpace>();

  auto &size = pmbp->pmb->mb_size;
  auto &lev = pmbp->pmb->mb_lev;
  auto overlaps = [](const RegionSize &s, const RefBox &b) {
    return s.x1max > b.x1min && s.x1min < b.x1max &&
           s.x2max > b.x2min && s.x2min < b.x2max &&
           s.x3max > b.x3min && s.x3min < b.x3max;
  };
  for (int m = 0; m < nmb; ++m) {
    const RegionSize &s = size.h_view(m);
    int target = 0;
    for (const auto &b : smr_boxes) {
      if (b.level > target && overlaps(s, b)) target = b.level;
    }
    if (inj_box_on) {
      for (const auto &b : inj_box) {
        if (b.level > target && overlaps(s, b)) target = b.level;
      }
    }
    if (si_box_on && si_box.level > target && overlaps(s, si_box)) target = si_box.level;
    if (amr_level > target && rho_max.h_view(m) > amr_rho_min) target = amr_level;
    const int level = lev.h_view(m) - pm->root_level;
    refine_flag.h_view(m + mbs) = (level < target) ? 1 : ((level > target) ? -1 : 0);
  }
  refine_flag.template modify<HostMemSpace>();
  refine_flag.template sync<DevExeSpace>();
}

}  // namespace
