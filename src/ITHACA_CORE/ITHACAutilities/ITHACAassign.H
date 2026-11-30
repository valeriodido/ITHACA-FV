/*---------------------------------------------------------------------------*\
     ██╗████████╗██╗  ██╗ █████╗  ██████╗ █████╗       ███████╗██╗   ██╗
     ██║╚══██╔══╝██║  ██║██╔══██╗██╔════╝██╔══██╗      ██╔════╝██║   ██║
     ██║   ██║   ███████║███████║██║     ███████║█████╗█████╗  ██║   ██║
     ██║   ██║   ██╔══██║██╔══██║██║     ██╔══██║╚════╝██╔══╝  ╚██╗ ██╔╝
     ██║   ██║   ██║  ██║██║  ██║╚██████╗██║  ██║      ██║      ╚████╔╝
     ╚═╝   ╚═╝   ╚═╝  ╚═╝╚═╝  ╚═╝ ╚═════╝╚═╝  ╚═╝      ╚═╝       ╚═══╝

 * In real Time Highly Advanced Computational Applications for Finite Volumes
 * Copyright (C) 2017 by the ITHACA-FV authors
-------------------------------------------------------------------------------
License
    This file is part of ITHACA-FV
    ITHACA-FV is free software: you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
    ITHACA-FV is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
    GNU Lesser General Public License for more details.
    You should have received a copy of the GNU Lesser General Public License
    along with ITHACA-FV. If not, see <http://www.gnu.org/licenses/>.
Namespace
    ITHACAutilites
Description
    Utilities to assign fields and BCs of OF fields
SourceFiles
    ITHACAassign.C
\*---------------------------------------------------------------------------*/

/// \file
/// Header file of the ITHACAassign file.
/// \dir
/// Directory containing the header and source files for the ITHACAassign files.

#ifndef ITHACAassign_H
#define ITHACAassign_H

#include "fvCFD.H"
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wold-style-cast"
#include <Eigen/Eigen>
#pragma GCC diagnostic pop
#include "Foam2Eigen.H"
#include "ITHACAerror.H"

/// Namespace to implement some useful assign operation of OF fields
namespace ITHACAutilities
{

//--------------------------------------------------------------------------
/// Alias used to block template deduction when we use multiple
/// arguments of the same Type in a templated function. Used to 
/// avoid ambiguity and allow easy conversion. 
/// I think in C++20 this can be replaced 
template<typename T>
using NonDeduced = typename Field<T>::value_type;

//--------------------------------------------------------------------------
/// Assign internal field
///
/// @param[in,out]  field  Field to which assign the internal field
/// @param          value  The value you want to assign
///
/// @tparam         Type   Type of field vector or scalar
///
template<typename Type>
void assignIF(GeometricField<Type, fvPatchField, volMesh>& field,
              Type value);

//--------------------------------------------------------------------------
/// Assign internal field
///
/// @param[in,out]  field  Field to which assign the internal field
/// @param          value  The value you want to assign
/// @param          indices The list of indices where you want assign
///
/// @tparam         Type   Type of field vector or scalar
///
template<typename Type>
void assignIF(GeometricField<Type, fvPatchField, volMesh>& field,
              Type& value, List<label>& indices);

//--------------------------------------------------------------------------
/// Assign internal field
///
/// @param[in,out]  field  Field to which assign the internal field
/// @param          value  The value you want to assign
/// @param          index  The index where you want assign
///
/// @tparam         Type   Type of field vector or scalar
///
template<typename Type>
void assignIF(GeometricField<Type, fvPatchField, volMesh>& field,
              Type& value, label index);

//--------------------------------------------------------------------------
/// Assign one to volScalarField
///
/// @param[in,out] s     field where you want to assign the internal field
///                      condition
/// @param         L     List of indices
///
void assignONE(volScalarField& s, List<label>& L);

//--------------------------------------------------------------------------
/// @brief Assign a Field<Type> to a boundary patch.
///
/// @param[in,out]  field  Field to which assign the internal field
/// @param          patchi The index of the patch where you want to assign
/// @param          value_field The Field of values to assign
///
template <class Type, template <class> class PatchField, class GeoMesh>
void assignPatchValue(GeometricField<Type, PatchField, GeoMesh>& field,
    const label patchi, const Field<NonDeduced<Type>>& value_field);

//--------------------------------------------------------------------------
/// @brief Assign a Eigen::Ref to a boundary patch, changing its values
///
/// @param[in,out]  field  Field to which assign the internal field
/// @param          patchi The index of the patch where you want to assign
/// @param          values The Eigen::Ref of values to assign
///
template <class Type, template <class> class PatchField, class GeoMesh>
void assignPatchValue(GeometricField<Type, PatchField, GeoMesh>& field,
    const label patchi,
    const Eigen::Ref<const Eigen::VectorXd>& values);

//--------------------------------------------------------------------------
/// @brief Assigns a uniform value to a boundary patch, changing its values
/// The NonDeduced<Type> is used to avoid ambiguity in type deduction, so
/// that easy conversion is allowed.
///
/// @param[in,out]  field  Field to which assign the internal field
/// @param          patchi The index of the patch where you want to assign
/// @param          value  The value you want to assign
///
template <class Type, template <class> class PatchField, class GeoMesh>
void assignPatchValue(GeometricField<Type, PatchField, GeoMesh>& field,
    const label patchi, const NonDeduced<Type>& value);

/// @brief Assigns the value to a (parametric) boundary patch.
/// Handles mixed types, where the refValue is set to the value given
/// Returns an error for fixedGradients and similar, as these should be set
/// using the appropriate function (assignBCGradient)
///
/// @param[in,out]  field  Field to which assign the internal field
/// @param          patchi The index of the patch where you want to assign
/// @param          value  The value you want to assign
template <class Type, template <class> class PatchField>
void assignBCValue(GeometricField<Type, PatchField, volMesh>& field,
    const label patchi, const Field<NonDeduced<Type>>& value);

/// @brief Assigns the value to a (parametric) boundary patch.
/// Handles mixed types, where the refValue is set to the value given
/// Returns an error for fixedGradients and similar, as these should be set
/// using the appropriate function (assignBCGradient).
/// Takes a Eigen::Ref as input
///
/// @param[in,out]  field  Field to which assign the internal field
/// @param          patchi The index of the patch where you want to assign
/// @param          value  The value you want to assign
template <class Type, template <class> class PatchField>
void assignBCValue(GeometricField<Type, PatchField, volMesh>& field,
    const label patchi,
    const Eigen::Ref<const Eigen::VectorXd>& value);

/// @brief Assigns the value to a (parametric) boundary patch.
/// Handles mixed types, where the refValue is set to the value given
/// Returns an error for fixedGradients and similar, as these should be set
/// using the appropriate function (assignBCGradient)
///
/// Takes a NonDeduced<Type> as input
/// @param[in,out]  field  Field to which assign the internal field
/// @param          patchi The index of the patch where you want to assign
/// @param          value  The value you want to assign
template <class Type, template <class> class PatchField>
void assignBCValue(GeometricField<Type, PatchField, volMesh>& field,
    const label patchi, const NonDeduced<Type>& value);

/// @brief Assigns the gradient to a boundary patch. To be used
/// on fixedGradient and similar boundary condtions.
///
/// @param[in,out]  field  Field to which the gradient is assigned
/// @param          patchi The index of the patch where you want to assign
/// @param          grads  The gradient you want to assign
template <class Type, template <class> class PatchField>
void assignBCGradient(GeometricField<Type, PatchField, volMesh>& field,
    const label patchi, const Field<NonDeduced<Type>>& grads);

/// @brief Assigns the gradient to a boundary patch. To be used
/// on fixedGradient and similar boundary condtions.
/// Takes a Eigen::Ref as input
/// @param[in,out]  field  Field to which the gradient is assigned
/// @param        patchi The index of the patch where you want to assign
/// @param          grads  The gradient you want to assign
template <class Type, template <class> class PatchField>
void assignBCGradient(GeometricField<Type, PatchField, volMesh>& field,
    const label patchi,
    const Eigen::Ref<const Eigen::VectorXd>& grads);

/// @brief Assigns the gradient to a boundary patch. To be used
/// on fixedGradient and similar boundary condtions.
/// Takes a NonDeduced<Type> as input
/// @param[in,out]  field  Field to which the gradient is assigned
/// @param        patchi The index of the patch where you want to assign
/// @param          grads  The gradient you want to assign
template <class Type, template <class> class PatchField>
void assignBCGradient(GeometricField<Type, PatchField, volMesh>& field,
    const label patchi, const NonDeduced<Type>& grads);

/// @brief Makes the boundary condition of a patch homogeneous, whatever its
/// type: zero gradient for fixedGradient (and derived), zero refValue and
/// refGrad for mixed, zero value for fixedValue and calculated. Other types
/// (zeroGradient, coupled, constraint) have nothing to set and are skipped.
///
/// @param[in,out]  field  Field whose patch is made homogeneous
/// @param          patchi The index of the patch
template <class Type, template <class> class PatchField>
void assignHomogeneousBC(GeometricField<Type, PatchField, volMesh>& field,
    const label patchi);

/// @brief Old interface, kept only so that existing code still compiles.
/// Forwards to assignBCGradient for fixedGradient (and derived) patches and to
/// assignBCValue for all the others, and prints a warning at every call.
///
/// @deprecated Use assignBCValue, assignBCGradient or assignPatchValue
///
/// @param[in,out]  field  Field where the BC is assigned
/// @param          patchi The index of the patch
/// @param          value  The value (or gradient) to assign
template <class Type, template <class> class PatchField>
[[deprecated("Use assignBCValue, assignBCGradient or assignPatchValue")]]
void assignBC(GeometricField<Type, PatchField, volMesh>& field,
    const label patchi, const NonDeduced<Type>& value);

//--------------------------------------------------------------------------
/// Change all Neumann boundary conditions to Dirichlet boundary conditions
///
/// @param[in,out]  field  Field of which the BCs need to be changed
/// @param          value  The value you want to assign
///
/// @tparam         Type   Type of field vector or scalar
///
template<typename Type>
void changeNeumann2Dirichlet(GeometricField<Type, fvPatchField, volMesh>&
                             field, Type& value);

//--------------------------------------------------------------------------
/// Assign zero internal field.
/// Change all non-zero Dirichlet boundary condition values to zero.
/// Change all Neumann boundary conditions to Dirichlet boundary conditions.
///
/// @param[in,out]  field  Field of which the BCs need to be changed
///
/// @tparam         Type   Type of field (vector or scalar)
///
template<typename Type>
void assignZeroDirichlet(GeometricField<Type, fvPatchField,
                         volMesh>& field);

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wcomment"
//------------------------------------------------------------------------------
/// Set value of a volScalarField to a constant inside a given box
///
/// @details    the Box must be defined with a 2*3 Eigen::MatrixXd in the
///             following way
///
///             @\[ Box=\\begin{bmatrix} x_1 & y_1 & z_1 @\ @\ \ x_2 & y_2 & z_2
///             @\ @\ @\end{bmatrix} @\]
///
///             where
///             @f$ x_1, y_1, z_1
///             @f$ and
///             @f$ x_2, y_2, z_2
///             @f$ are the coordinates of the two corners defining the box.
///
/// @param[in]  field  The field.
/// @param[in]  Box    The box.
/// @param[in]  value  The value you want to give to the volScalarField
///
/// @tparam     Type   Type of field can be scalar or vector
///
template<typename Type>
void setBoxToValue(GeometricField<Type, fvPatchField, volMesh>& field,
                   Eigen::MatrixXd Box, Type value);
#pragma GCC diagnostic pop

//--------------------------------------------------------------------------
/// @brief      Change the boundary condition type for a GeometricField
///
/// @param      field   The field
/// @param[in]  BCtype  The The BC type you want to set
/// @param[in]  BC_ind  The BC index
///
/// @tparam     Type    The type of field it can be scalar or vector
///
template<class Type>
void changeBCtype(GeometricField<Type, fvPatchField, volMesh>&
                  field, word BCtype, label BC_ind);


//--------------------------------------------------------------------------
/// @brief      Sets some given Indices of a list of objects to given values
///
/// @param      ind2set       The indices of the list that you want to assign
/// @param      value2set     The values you want to set
/// @param      movingIDS     The index of the list in the original list that you want to assign
/// @param      originalList  The original list
///
/// @tparam     Type          Type of list (scalar or vector)
///
template<typename Type>
void setIndices2Value(labelList& ind2set, List<Type>& value2set,
                      labelList& movingIDS, List<Type>& originalList);

//--------------------------------------------------------------------------
/// @brief      Assign value of a boundary condition of type "mixed"
///
/// @param[in,out]   field      Field
/// @param[in]       BC_ind     Index of the boundary patch
/// @param[in]       value      Reference fixed value
/// @param[in]       grad       Reference normal gradient
/// @param[in]       valueFrac  Weight field
///
/// @tparam          Type       Type of the field, it can be scalar or vector.
///
template<typename Type>
void assignMixedBC(GeometricField<Type, fvPatchField, volMesh>& field,
                   label BC_ind, Eigen::MatrixXd& value,
                   Eigen::MatrixXd& grad, Eigen::MatrixXd& valueFrac);


//--------------------------------------------------------------------------
/// @brief      Assign value of a boundary condition of type "mixed"
///
/// @param[in,out]   field      Field
/// @param[in]       BC_ind     Index of the boundary patch
/// @param[in]       value      Reference fixed value
/// @param[in]       grad       Reference normal gradient
/// @param[in]       valueFrac  Weight field
///
/// @tparam          Type      Type of the field, it can be scalar or vector.
///
template<typename Type>
void assignMixedBC(GeometricField<Type, fvPatchField, volMesh>& field,
                   label BC_ind, List<Type>& value,
                   List<Type>& grad, List<scalar>& valueFrac);


//------------------------------------------------------------------------------
/// @brief      Set a field of type vol[Scalar|Vector|Tensor]Field to 0
///
/// @param      f1 field to set to 0
///
template<typename T>
void setToZero(T& f1);

}

#endif
