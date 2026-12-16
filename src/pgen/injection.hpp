#ifndef PGEN_INJECTION_HPP_
#define PGEN_INJECTION_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file injection.hpp
//! \brief Tejeda & Rosswog (2013, TR13) generalized Newtonian potential for a
//! Schwarzschild black hole.  G = M = c = 1; valid only for r > 2.

#include <math.h>

#include "athena.hpp"

// TR13 acceleration (velocity dependent).
KOKKOS_INLINE_FUNCTION
void TR13Accel(Real x, Real y, Real z, Real xdot, Real ydot, Real zdot,
               Real &xddot, Real &yddot, Real &zddot) {
  const Real r = sqrt(x*x + y*y + z*z);
  const Real rm2 = r - 2.0;
  const Real rv = x*xdot + y*ydot + z*zdot;
  const Real rxvx = y*zdot - z*ydot;
  const Real rxvy = z*xdot - x*zdot;
  const Real rxvz = x*ydot - y*xdot;
  const Real rxvsq = rxvx*rxvx + rxvy*rxvy + rxvz*rxvz;
  const Real rinv5 = 1.0/(r*r*r*r*r);
  const Real fac1 = -rinv5*(rm2*rm2 + 3.0*rxvsq);
  const Real fac2 = 2.0*rv/(r*r*rm2);
  xddot = x*fac1 + xdot*fac2;
  yddot = y*fac1 + ydot*fac2;
  zddot = z*fac1 + zdot*fac2;
}

// Conserved specific orbital energy eg and angular momentum hg.
KOKKOS_INLINE_FUNCTION
void TR13Orb(Real x, Real y, Real z, Real xdot, Real ydot, Real zdot,
             Real &eg, Real &hg) {
  const Real r = sqrt(x*x + y*y + z*z);
  const Real rm2 = r - 2.0;
  const Real rv = x*xdot + y*ydot + z*zdot;
  const Real rxvx = y*zdot - z*ydot;
  const Real rxvy = z*xdot - x*zdot;
  const Real rxvz = x*ydot - y*xdot;
  const Real rxvsq = rxvx*rxvx + rxvy*rxvy + rxvz*rxvz;
  eg = 0.5/(rm2*rm2)*(rv*rv + rm2/r*rxvsq) - 1.0/r;
  hg = r/rm2*sqrt(rxvsq);
}

// Whether infalling gas with (eg, hg) clears the centrifugal barrier, whose peak is at
// r* = [hg^2 - sqrt(hg^4 - 12 hg^2)]/2 (none for hg^2 < 12).
KOKKOS_INLINE_FUNCTION
bool TR13Captured(Real eg, Real hg) {
  const Real h2 = hg*hg;
  if (h2 < 12.0) return true;
  const Real rs = 0.5*(h2 - sqrt(h2*h2 - 12.0*h2));
  return eg > 0.5*h2*(rs - 2.0)/(rs*rs*rs) - 1.0/rs;
}

// Velocity-dependent TR13 potential.  Its gradient at v = 0 is not the static force; use
// TR13StaticPot for hydrostatic equilibrium.
KOKKOS_INLINE_FUNCTION
Real TR13Pot(Real x, Real y, Real z, Real xdot, Real ydot, Real zdot) {
  const Real r = sqrt(x*x + y*y + z*z);
  const Real rm2 = r - 2.0;
  const Real rv = x*xdot + y*ydot + z*zdot;
  const Real rxvx = y*zdot - z*ydot;
  const Real rxvy = z*xdot - x*zdot;
  const Real rxvz = x*ydot - y*xdot;
  const Real rxvsq = rxvx*rxvx + rxvy*rxvy + rxvz*rxvz;
  return -1.0/r - 2.0*(r - 1.0)*rv*rv/(r*r*rm2*rm2) - rxvsq/(r*r*rm2);
}

// Potential of the TR13 force at rest: Phi_s = -1/r + 2/r^2 - 4/(3 r^3).
KOKKOS_INLINE_FUNCTION
Real TR13StaticPot(Real r) {
  const Real u = 1.0/r;
  return -u + 2.0*u*u - (4.0/3.0)*u*u*u;
}

#endif  // PGEN_INJECTION_HPP_
