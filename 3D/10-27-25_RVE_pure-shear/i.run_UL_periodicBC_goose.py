import argparse
import sys

import GMatTensor.Cartesian3d
import GMatElastoPlasticFiniteStrainSimo.Cartesian3d as GMat
import GooseFEM
import numpy as np
import os
from srcTopDown.helper_functions.nodes_periodic import nodesPeriodic3D
from srcTopDown.helper_functions.gmsh.parser_3D import parse_msh
from srcTopDown.helper_functions.newton_raphson import newton_raphson_single
from srcTopDown.helper_functions.element_erosion import element_erosion_3D_PBC_singlemat
import srcTopDown.plot_functions.RVE_plot_3d as pf
import time
# mesh
# ----
start_time = time.time()
 
# define mesh
print("running a GooseFEM static example...")
mesh = GooseFEM.Mesh.Hex8.Regular(10, 10, 10)

ndim = 3

# mesh definition, displacement, external forces
coor = mesh.coor
conn = mesh.conn

# connChz = np.vstack((connCohParticle, connCohInterface))
dofs = mesh.dofs

nelem = mesh.nelem

# create control nodes
control = GooseFEM.Tyings.Control(coor, dofs)

# add control nodes
coor = control.coor

# list of prescribed DOFs (fixed node + control nodes)
iip = np.concatenate((
    dofs[np.array([mesh.nodesFrontBottomLeftCorner]), 0],
    dofs[np.array([mesh.nodesFrontBottomLeftCorner]), 1],
    dofs[np.array([mesh.nodesFrontBottomLeftCorner]), 2],    
    control.controlDofs[0],
    control.controlDofs[1],
    control.controlDofs[2]
))

# ----- NODES PERIODIC?? -----
tyinglist = mesh.nodesPeriodic
# ----- NODES PERIODIC?? -----


# initialize my periodic boundary condition class
periodicity = GooseFEM.Tyings.Periodic(coor, control.dofs, control.controlDofs, tyinglist, iip)
dofs = periodicity.dofs

# simulation variables
# --------------------

# vector definition
vector = GooseFEM.VectorPartitionedTyings(dofs, periodicity.Cdu, periodicity.Cdp, periodicity.Cdi)

# element definition
elem = GooseFEM.Element.Hex8.Quadrature(vector.AsElement(coor, conn))    
elem0 = GooseFEM.Element.Hex8.Quadrature(vector.AsElement(coor, conn))
nipBulk = elem.nip
# nodal quantities
disp = np.zeros_like(coor)
du = np.zeros_like(coor)  # iterative displacement update
fint = np.zeros_like(coor)  # internal force
fext = np.zeros_like(coor)  # external force


# DOF values
Fext = np.zeros([periodicity.nni])
Fint = np.zeros([periodicity.nni])

# material definition
# -------------------
# matrix material
mat = GMat.LinearHardeningDamage2d(
    K=np.ones([nelem, nipBulk])*170,
    G=np.ones([nelem, nipBulk])*80,
    tauy0=np.ones([nelem, nipBulk])*5.0,
    H=np.ones([nelem, nipBulk])*1.0,
    D1=np.ones([nelem, nipBulk])*0.1,
    D2=np.ones([nelem, nipBulk])*0.2,
    D3=np.ones([nelem, nipBulk])*-1.7    
    )


# allocate system matrix
K = GooseFEM.MatrixPartitionedTyings(dofs, periodicity.Cdu, periodicity.Cdp)
Solver = GooseFEM.MatrixPartitionedTyingsSolver()

K.clear()
I2 = GMatTensor.Cartesian3d.Array2d(mat.shape).I2  
ue = vector.AsElement(disp, conn)
coore = vector.AsElement(coor, conn) 
elem.gradN_vector((ue), mat.F)
mat.F += I2
mat.refresh()
fe = elem.Int_gradN_dot_tensor2_dV(mat.Sig)
Ke = elem.Int_gradN_dot_tensor4_dot_gradNT_dV(mat.C)
K.assemble(Ke, conn)
K.finalize()

# pre-process
# plot
# ----
parser = argparse.ArgumentParser()
parser.add_argument("--plot", action="store_true", help="Plot result")
parser.add_argument("--save", action="store_true", help="Save plot (plot not shown)")
args = parser.parse_args(sys.argv[1:])
if args.plot:    
    import matplotlib.pyplot as plt
    plt.style.use(["goose", "goose-latex"])
    # pf.plot_materials(coor, conn, mat, args, labels=["Matrix", "Interface", "Particle"])


# internal force of the right hand side per element and assembly
fint = vector.AssembleNode(fe, conn)

# initial residual
fres = fext - fint

# solve
# -----
ninc = 2001
max_iter = 50
tangent = True

# initialize stress/strain arrays for eq. plastic strain / mises stress plot
epseq = np.zeros(ninc)
sigeq = np.zeros(ninc)

# ue = vector.AsElement(disp)
# du = np.zeros_like(disp)
initial_guess = np.zeros_like(disp)
total_increment = np.zeros_like(disp)
elem_failed_prev = []
to_be_deleted = []
damage_prev = []


# deformation gradient pure shear
F = np.array(
        [
            [1.0, (0.05/ninc), 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ]
    )

# create HDF File
keywords = ["stress", "strain", "damage", "failed_elements", "triaxiality"]
      
for ilam, lam in enumerate(np.linspace(0.0, 1.0, ninc)):
    #damage_prev = mat.D_damage.copy()
    #disp, elem, mat = element_erosion_3D_PBC(Solver, vector, conn, mat, damage_prev, elem, elem0, fe,                                                                      
    #                                                                fext, disp, elem_to_delete, K, fe, I2, coor)
    if ilam == 500:
        break
    converged = False

    mat.increment()
    damage_prev = mat.D_damage.copy()

    disp += initial_guess
    disp, elem, mat, converged, total_increment, res, iter = newton_raphson_single(disp, initial_guess, max_iter, control, vector, conn, elem0, elem, mat,
                                                                       ue, fe, fint, Ke, K, fext, Fext, Fint, Solver, du, F, I2, coor, RES_TOL=1e-06)
    
    if not converged:
        print (f"Increment {ilam}/{ninc} DID NOT converged at Iter {iter}. Results printed.")
        break
        raise RuntimeError(f"Load step {ilam} failed to converge.")
    # element erosion
    if converged:
        D = mat.D_damage  # keep original intact

        # Create a mask for elements that are still alive
        alive_mask = np.ones(D.shape[0], dtype=bool)
        if elem_failed_prev:
            alive_mask[list(elem_failed_prev)] = False

        # Check for failure only on alive elements
        mask = np.any(D >= 1, axis=1) & alive_mask
        newly_failed = set(np.nonzero(mask)[0])

        if newly_failed:
            # Update previously failed elements
            elem_failed_prev.update(newly_failed)
            to_be_deleted.extend(newly_failed)
            print(f"INFO: Element(s) failed of material: {list(newly_failed)}.")

            disp, elem, mat = element_erosion_3D_PBC_singlemat(Solver, vector, conn, mat, damage_prev, elem, elem0, fe,                                                                      
                                                                fext, disp, newly_failed, K, fe, I2, coor)
            damage_prev = mat.D_damage.copy()

        # accumulate strains and stresses
        epseq[ilam] = np.average(GMat.Epseq(np.average(GMat.Strain(mat.F), axis=1)))
        sigeq[ilam] = np.average(GMat.Sigeq(np.average(mat.Sig, axis=1)))
        print (f"Increment {ilam}/{ninc} converged at Iter {iter}, Residual = {res}")
        initial_guess = 0.3 * total_increment

        #if ilam % 10 == 0:
        #    plot_data = pf.prepare_plot_data(elem, mat, conn, coor, disp)
        #    pf.write_XDMF(plot_data, keywords, ilam)
        continue


# post-processing
# --- Write each increment as a separate XDMF file ---  


end_time = time.time()

elapsed_time = end_time - start_time
print(f"Simulation took {elapsed_time:.2f} seconds.")

if args.plot:
    plot_data = pf.prepare_plot_data(elem, mat, conn, coor, disp)
    pf.plot_3d(plot_data, "stress", args)
    pf.plot_3d(plot_data, "strain", args)
    pf.plot_3d(plot_data, "damage", args)
    pf.plot_3d(plot_data, "triaxiality", args)
    pf.plot_3d(plot_data, "failed_elements", args)