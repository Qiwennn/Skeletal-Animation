#include "IK.h"
#include "FK.h"
#include "minivectorTemplate.h"
#include <Eigen/Dense>
#include <adolc/adolc.h>
#include <cassert>
#if defined(_WIN32) || defined(WIN32)
  #ifndef _USE_MATH_DEFINES
    #define _USE_MATH_DEFINES
  #endif
#endif
#include <math.h>
using namespace std;

// CSCI 520 Computer Animation and Simulation
// Jernej Barbic and Yijing Li

namespace
{

// Converts degrees to radians.
template<typename real>
inline real deg2rad(real deg) { return deg * M_PI / 180.0; }

template<typename real>
Mat3<real> Euler2Rotation(const real angle[3], RotateOrder order)
{
  Mat3<real> RX = Mat3<real>::getElementRotationMatrix(0, deg2rad(angle[0]));
  Mat3<real> RY = Mat3<real>::getElementRotationMatrix(1, deg2rad(angle[1]));
  Mat3<real> RZ = Mat3<real>::getElementRotationMatrix(2, deg2rad(angle[2]));

  switch(order)
  {
    case RotateOrder::XYZ:
      return RZ * RY * RX;
    case RotateOrder::YZX:
      return RX * RZ * RY;
    case RotateOrder::ZXY:
      return RY * RX * RZ;
    case RotateOrder::XZY:
      return RY * RZ * RX;
    case RotateOrder::YXZ:
      return RZ * RX * RY;
    case RotateOrder::ZYX:
      return RX * RY * RZ;
  }
  assert(0);
}

// Performs forward kinematics, using the provided "fk" class.
// This is the function whose Jacobian matrix will be computed using adolc.
// numIKJoints and IKJointIDs specify which joints serve as handles for IK:
//   IKJointIDs is an array of integers of length "numIKJoints"
// Input: numIKJoints, IKJointIDs, fk, eulerAngles (of all joints)
// Output: handlePositions (world-coordinate positions of all the IK joints; length is 3 * numIKJoints)
template<typename real>
void forwardKinematicsFunction(
    int numIKJoints, const int * IKJointIDs, const FK & fk,
    const std::vector<real> & eulerAngles, std::vector<real> & handlePositions)
{
    // Students should implement this.
    // The implementation of this function is very similar to function computeLocalAndGlobalTransforms in the FK class.
    // The recommended approach is to first implement FK::computeLocalAndGlobalTransforms.
    // Then, implement the same algorithm into this function. To do so,
    // you can use fk.getJointUpdateOrder(), fk.getJointRestTranslation(), and fk.getJointRotateOrder() functions.
    // Also useful is the multiplyAffineTransform4ds function in minivectorTemplate.h .
    // It would be in principle possible to unify this "forwardKinematicsFunction" and FK::computeLocalAndGlobalTransforms(),
    // so that code is only written once. We considered this; but it is actually not easily doable.
    // If you find a good approach, feel free to document it in the README file, for extra credit.
    int numJoints = fk.getNumJoints();
    
    // store rotation matrix of each joint
    std::vector< Mat3<real> > globalR(numJoints);
    // store transform of each joint
    std::vector< Vec3<real> > globalT(numJoints);
    
    // iterate each joint from parents
    for(int i = 0; i < numJoints; i++)
    {
        int jointID = fk.getJointUpdateOrder(i);
        int parentID = fk.getJointParent(jointID);
        
        // get joint's euler angles
        real euler[3] = { eulerAngles[3*jointID+0], eulerAngles[3*jointID+1], eulerAngles[3*jointID+2] };
        
        // transform to rotation matrix
        Mat3<real> R_euler = Euler2Rotation(euler, fk.getJointRotateOrder(jointID));
        
        // get orientation
        Vec3d orient_d = fk.getJointOrient(jointID);
        // convert double to real
        real orient[3] = { (real)orient_d[0], (real)orient_d[1], (real)orient_d[2] };
        
        // transform orientation to rotation maxtrix
        Mat3<real> R_orient = Euler2Rotation(orient, RotateOrder::XYZ);
        
        // local rotation
        Mat3<real> R_local = R_orient * R_euler;
        
        // local translation
        Vec3d t_d = fk.getJointRestTranslation(jointID);
        // convert double to 3D vector real
        Vec3<real> t_local( (real)t_d[0], (real)t_d[1], (real)t_d[2] );
        
        if(parentID >= 0)
            
        {
            // global rotation
            globalR[jointID] = globalR[parentID] * R_local;
            // global transform
            globalT[jointID] = globalR[parentID] * t_local + globalT[parentID];
        }
        else
        {
            globalR[jointID] = R_local;
            globalT[jointID] = t_local;
        }
    }
     // get and store handles' global transform
    for(int i = 0; i < numIKJoints; i++)
    {
        int handleID = IKJointIDs[i];
        handlePositions[3*i+0] = globalT[handleID][0];
        handlePositions[3*i+1] = globalT[handleID][1];
        handlePositions[3*i+2] = globalT[handleID][2];
    }
}
                

} // end anonymous namespaces

IK::IK(int numIKJoints, const int * IKJointIDs, FK * inputFK, int adolc_tagID)
{
  this->numIKJoints = numIKJoints;
  this->IKJointIDs = IKJointIDs;
  this->fk = inputFK;
  this->adolc_tagID = adolc_tagID;

  FKInputDim = fk->getNumJoints() * 3;
  FKOutputDim = numIKJoints * 3;

  train_adolc();
}

void IK::train_adolc()
{
  // Students should implement this.
  // Here, you should setup adol_c:
  //   Define adol_c inputs and outputs. 
  //   Use the "forwardKinematicsFunction" as the function that will be computed by adol_c.
  //   This will later make it possible for you to compute the gradient of this function in IK::doIK
  //   (in other words, compute the "Jacobian matrix" J).
  // See ADOLCExample.cpp .
    trace_on(adolc_tagID);
    
    // store input
    vector<adouble> x(FKInputDim);
    for(int i = 0; i < FKInputDim; i++)
    {
        x[i] <<= 0.0;
    }
    
    // store output
    vector<adouble> y(FKOutputDim);
    
    // run
    forwardKinematicsFunction(numIKJoints, IKJointIDs, *fk, x, y);
    
    // get output
    vector<double> y_val(FKOutputDim);
    
    for(int i = 0; i < FKOutputDim; i++)
    {
        y[i] >>= y_val[i];
    }
    // stop
    trace_off();
}


void IK::doIK(const Vec3d * targetHandlePositions, Vec3d * jointEulerAngles)
{
  // You may find the following helpful:
  int numJoints = fk->getNumJoints(); // Note that is NOT the same as numIKJoints!

  // Students should implement this.
  // Use adolc to evalute the forwardKinematicsFunction and its gradient (Jacobian). It was trained in train_adolc().
  // Specifically, use ::function, and ::jacobian .
  // See ADOLCExample.cpp .
  //
  // Use it implement the Tikhonov IK method (or the pseudoinverse method for extra credit).
  // Note that at entry, "jointEulerAngles" contains the input Euler angles. 
  // Upon exit, jointEulerAngles should contain the new Euler angles.
    vector<double> x(FKInputDim);
    // convert 2D array to 1D array
    for(int i = 0; i < numJoints; i++)
    {
        x[3*i+0] = jointEulerAngles[i][0];
        x[3*i+1] = jointEulerAngles[i][1];
        x[3*i+2] = jointEulerAngles[i][2];
    }
    
    // calculate current position
    vector<double> y(FKOutputDim);
    ::function(adolc_tagID, FKOutputDim, FKInputDim, x.data(), y.data());
    
    vector<double> jacobian_1D(FKOutputDim * FKInputDim);
    vector<double*> jacobian(FKOutputDim);
    for(int i = 0; i < FKOutputDim; i++)
        jacobian[i] = &jacobian_1D[i * FKInputDim];
    // calculate jacobian matrix
    ::jacobian(adolc_tagID, FKOutputDim, FKInputDim, x.data(), jacobian.data());
    
    // move data to Eigen
    Eigen::MatrixXd J(FKOutputDim, FKInputDim);
    for(int i = 0; i < FKOutputDim; i++)
        for(int j = 0; j < FKInputDim; j++)
            J(i, j) = jacobian[i][j];
    
    // calculate distance between target and current position
    Eigen::VectorXd delta_b(FKOutputDim);
    for(int i = 0; i < numIKJoints; i++)
    {
        delta_b(3*i+0) = targetHandlePositions[i][0] - y[3*i+0];
        delta_b(3*i+1) = targetHandlePositions[i][1] - y[3*i+1];
        delta_b(3*i+2) = targetHandlePositions[i][2] - y[3*i+2];
    }
    
    double alpha = 0.001;
    
    // create identity matrix I
    Eigen::MatrixXd I = Eigen::MatrixXd::Identity(FKInputDim, FKInputDim);
    Eigen::MatrixXd LHS = J.transpose() * J + alpha * I;
    Eigen::VectorXd RHS = J.transpose() * delta_b;
    
    // solve for delta theta
    Eigen::VectorXd delta_theta = LHS.ldlt().solve(RHS);
    
    for(int i = 0; i < numJoints; i++)
    {
        jointEulerAngles[i][0] += delta_theta(3*i+0);
        jointEulerAngles[i][1] += delta_theta(3*i+1);
        jointEulerAngles[i][2] += delta_theta(3*i+2);
    }
}

