# 3D Character Kinematics and Skinning
# Demo Video
<img width="800" height="499" alt="dev-ezgif com-video-to-gif-converter" src="https://github.com/user-attachments/assets/79c14fab-f5eb-4516-9834-439eb4e5a2b9" />


# What’s Implemented

# 1) Forward Kinematics (FK) traversal
- Where: `IK.cpp` (`forwardKinematicsFunction()`) and `FK.cpp`.
- What:
  - Converts current joint Euler angles and rest orientations into 3x3 rotation matrices.
  - Traverses the skeleton hierarchy using a pre-computed topological update order to ensure parent transforms are evaluated before children.
  - Computes global transformations for each joint using R_global = R_parent * R_local and T_global = R_parent * T_local + T_parent.
  - Evaluates the 4x4 skinning matrices using the inverse of rest global transforms.

# 2) Linear Blend Skinning (LBS)
- Where: `skinning.cpp` (`applySkinning()`).
- What:
  - Converts 3D rest positions of mesh vertices into 4D homogeneous coordinates.
  - Iterates through all influencing joints for each vertex to apply the respective 4x4 skinning transformation matrix.
  - Multiplies the resulting transformed positions by the corresponding skinning weights and accumulates them to finalize the deformed 3D mesh.

# 3) ADOL-C computation graph recording
- Where: `IK.cpp` (`train_adolc()`).
- What:
  - Marks joint Euler angles as active input variables and target handle positions as passive output variables.
  - Executes the templated FK function using adouble types to trace all underlying mathematical operations.
  - Records the complete computation graph into a tape for real-time automatic differentiation.

# 4) Jacobian evaluation and error computation
- Where: `IK.cpp` (`doIK()`).
- What:
  - Plays back the ADOL-C tape using the current joint angles to extract the exact Jacobian matrix (`::jacobian()`).
  - Transfers the 1D C-style Jacobian array into a dynamic `Eigen::MatrixXd` for linear algebra operations.
  - Calculates the positional error vector (delta_b = target_pos - current_pos) between the target end-effector position and its current location.

# 5) Tikhonov Regularization (IK Solver)
- Where: `IK.cpp` (`doIK()`).
- What:
  - Implements Damped Least Squares to solve the highly non-linear and under-constrained Inverse Kinematics problem.
  - Constructs the stable linear system (J^T * J + alpha * I) * delta_theta = J^T * delta_b to prevent singularities and erratic joint snapping (using damping parameter alpha = 0.001).
  - Solves the system efficiently using Eigen's robust LDLT matrix decomposition (`.ldlt().solve()`).
  - Applies the calculated angle increments (delta_theta) back to the global joint Euler angles to seamlessly update the character's pose.
