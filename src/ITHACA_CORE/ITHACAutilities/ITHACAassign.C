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
\*---------------------------------------------------------------------------*/
#include "ITHACAassign.H"
#include "mixedFvPatchFields.H"

namespace ITHACAutilities
{

namespace
{
    template <class Type>
    void setGradient(fixedGradientFvPatchField<Type>& pf, const Field<Type>& grad)
    {
        pf.gradient() = grad;
        // For fixedFluxPressure type, the gradient must be registered at the current timeStep
        if constexpr (std::is_same_v<Type, scalar>)
        {
            if (isA<fixedFluxPressureFvPatchScalarField>(pf))
            {
                // Maybe there is a better way than dynamic casting?
                // This is needed because pf is still a reference to the base gradient class
                fixedFluxPressureFvPatchScalarField& ffp = refCast<fixedFluxPressureFvPatchScalarField>(pf);
                ffp.updateSnGrad(grad);
                ffp.evaluate();
            }
        }
    }

    // This may be temporary, maybe a better fix relies on an updated foam2Eigen
    template <class Type>
    Field<Type> eigenToField(const Eigen::Ref<const Eigen::VectorXd>& values,
        const label size)
    {
        constexpr label nComponents = pTraits<Type>::nComponents;
        if (values.size() != size * nComponents)
        {
            FatalErrorInFunction
                << "The size of the Eigen vector is not compatible with the number of components of the field"
                << exit(FatalError);
        }
        Field<Type> out(size);
        Eigen::Map<Eigen::VectorXd>(reinterpret_cast<scalar*>(out.data()), size * nComponents) = values;
        return out;
    }
}

template<typename Type>
void assignIF(GeometricField<Type, fvPatchField, volMesh>& s,
              Type value)
{
    for (label i = 0; i < s.internalField().size(); i++)
    {
        s.ref()[i] = value;
    }
}

template void assignIF(
    GeometricField<scalar, fvPatchField, volMesh>& field, scalar value);
template void assignIF(
    GeometricField<vector, fvPatchField, volMesh>& field, vector value);

template<typename Type>
void assignIF(GeometricField<Type, fvPatchField, volMesh>& s,
              Type& value, List<label>& indices)
{
    for (label i = 0; i < indices.size(); i++)
    {
        s.ref()[indices[i]] = value;
    }
}

template void assignIF(GeometricField<scalar, fvPatchField, volMesh>& s,
                       scalar& value, List<label>& indices);
template void assignIF(GeometricField<vector, fvPatchField, volMesh>& s,
                       vector& value, List<label>& indices);

template<typename Type>
void assignIF(GeometricField<Type, fvPatchField, volMesh>& s,
              Type& value, label index)
{
    s.ref()[index] = value;
}

template void assignIF(GeometricField<scalar, fvPatchField, volMesh>& field,
                       scalar& value, label index);
template void assignIF(GeometricField<vector, fvPatchField, volMesh>& field,
                       vector& value, label index);

void assignONE(volScalarField& s, List<label>& L)
{
    for (label i = 0; i < L.size(); i++)
    {
        s.ref()[L[i]] = 1;
    }
}

template <class Type, template <class> class PatchField, class GeoMesh>
void assignPatchValue(GeometricField<Type, PatchField, GeoMesh>& field,
    const label patchi, const Field<NonDeduced<Type>>& value_field)
{
    if (field.boundaryField()[patchi].size() != value_field.size())
    {
        FatalErrorInFunction
            << "The size of the field given to assignPatchValue is not equal to the size of the patch "
            << field.mesh().boundary()[patchi].name()
            << exit(FatalError);
    }
    if constexpr (std::is_same_v<GeoMesh, volMesh>)
    {
        fvPatchField<Type>& pf = field.boundaryFieldRef()[patchi];
        pf == value_field;
        // Update the gradient of the patch after the value update
        if (isA<fixedGradientFvPatchField<Type>>(pf))
        {
            const Field<Type> grad(
                (value_field - pf.patchInternalField()) * pf.patch().deltaCoeffs());
            setGradient(refCast<fixedGradientFvPatchField<Type>>(pf), grad);
        } else if (isA<mixedFvPatchField<Type>>(pf))
        {
            // This should make future correctBoundaryConditions() calls safe
            refCast<mixedFvPatchField<Type>>(pf).refValue() = value_field;
        }
    } else if constexpr (std::is_same_v<GeoMesh, surfaceMesh>)
    {
        field.boundaryFieldRef()[patchi] == value_field;
    } else if constexpr (std::is_same_v<GeoMesh, pointMesh>)
    {
        field.boundaryField()[patchi].setInInternalField(field.primitiveFieldRef(), value_field);
    }
}


// Explicit template instantiations, add if needed. Maybe a macro?
template void assignPatchValue(GeometricField<scalar, fvPatchField, volMesh>& field,
    const label patchi, const Field<scalar>& value_field);
template void assignPatchValue(GeometricField<vector, fvPatchField, volMesh>& field,
    const label patchi, const Field<vector>& value_field);
template void assignPatchValue(GeometricField<tensor, fvPatchField, volMesh>& field,
    const label patchi, const Field<tensor>& value_field);

template void assignPatchValue(GeometricField<scalar, fvsPatchField, surfaceMesh>& field,
    const label patchi, const Field<scalar>& value_field);
template void assignPatchValue(GeometricField<vector, fvsPatchField, surfaceMesh>& field,
    const label patchi, const Field<vector>& value_field);
template void assignPatchValue(GeometricField<tensor, fvsPatchField, surfaceMesh>& field,
    const label patchi, const Field<tensor>& value_field);

template void assignPatchValue(GeometricField<scalar, pointPatchField, pointMesh>& field,
    const label patchi, const Field<scalar>& value_field);
template void assignPatchValue(GeometricField<vector, pointPatchField, pointMesh>& field,
    const label patchi, const Field<vector>& value_field);
template void assignPatchValue(GeometricField<tensor, pointPatchField, pointMesh>& field,
    const label patchi, const Field<tensor>& value_field);


template <class Type, template <class> class PatchField, class GeoMesh>
void assignPatchValue(GeometricField<Type, PatchField, GeoMesh>& field,
    const label patchi,
    const Eigen::Ref<const Eigen::VectorXd>& values)
{
    if (field.boundaryField()[patchi].size() * pTraits<Type>::nComponents != values.size())
    {
        FatalErrorInFunction
            << "The size of the Eigen vector given to assignPatchValue is not equal to the size of the patch "
            << field.mesh().boundary()[patchi].name()
            << exit(FatalError);
    }
    assignPatchValue(field, patchi, eigenToField<Type>(values, field.boundaryField()[patchi].size()));
}

// Explicit template instantiations, as above
template void assignPatchValue(GeometricField<scalar, fvPatchField, volMesh>& field,
    const label patchi, const Eigen::Ref<const Eigen::VectorXd>& values);
template void assignPatchValue(GeometricField<vector, fvPatchField, volMesh>& field,
    const label patchi, const Eigen::Ref<const Eigen::VectorXd>& values);
template void assignPatchValue(GeometricField<tensor, fvPatchField, volMesh>& field,
    const label patchi, const Eigen::Ref<const Eigen::VectorXd>& values);

template void assignPatchValue(GeometricField<scalar, fvsPatchField, surfaceMesh>& field,
    const label patchi, const Eigen::Ref<const Eigen::VectorXd>& values);
template void assignPatchValue(GeometricField<vector, fvsPatchField, surfaceMesh>& field,
    const label patchi, const Eigen::Ref<const Eigen::VectorXd>& values);
template void assignPatchValue(GeometricField<tensor, fvsPatchField, surfaceMesh>& field,
    const label patchi, const Eigen::Ref<const Eigen::VectorXd>& values);

template void assignPatchValue(GeometricField<scalar, pointPatchField, pointMesh>& field,
    const label patchi, const Eigen::Ref<const Eigen::VectorXd>& values);
template void assignPatchValue(GeometricField<vector, pointPatchField, pointMesh>& field,
    const label patchi, const Eigen::Ref<const Eigen::VectorXd>& values);
template void assignPatchValue(GeometricField<tensor, pointPatchField, pointMesh>& field,
    const label patchi, const Eigen::Ref<const Eigen::VectorXd>& values);


template <class Type, template <class> class PatchField, class GeoMesh>
void assignPatchValue(GeometricField<Type, PatchField, GeoMesh>& field,
    const label patchi, const NonDeduced<Type>& value)
{
    const Field<Type> value_field(field.boundaryField()[patchi].size(), value);
    assignPatchValue(field, patchi, value_field);
}

// Explicit template instantiations, as above
template void assignPatchValue(GeometricField<scalar, fvPatchField, volMesh>& field,
    const label patchi, const NonDeduced<scalar>& value);
template void assignPatchValue(GeometricField<vector, fvPatchField, volMesh>& field,
    const label patchi, const NonDeduced<vector>& value);
template void assignPatchValue(GeometricField<tensor, fvPatchField, volMesh>& field,
    const label patchi, const NonDeduced<tensor>& value);

template void assignPatchValue(GeometricField<scalar, fvsPatchField, surfaceMesh>& field,
    const label patchi, const NonDeduced<scalar>& value);
template void assignPatchValue(GeometricField<vector, fvsPatchField, surfaceMesh>& field,
    const label patchi, const NonDeduced<vector>& value);
template void assignPatchValue(GeometricField<tensor, fvsPatchField, surfaceMesh>& field,
    const label patchi, const NonDeduced<tensor>& value);

template void assignPatchValue(GeometricField<scalar, pointPatchField, pointMesh>& field,
    const label patchi, const NonDeduced<scalar>& value);
template void assignPatchValue(GeometricField<vector, pointPatchField, pointMesh>& field,
    const label patchi, const NonDeduced<vector>& value);
template void assignPatchValue(GeometricField<tensor, pointPatchField, pointMesh>& field,
    const label patchi, const NonDeduced<tensor>& value);


template <class Type, template <class> class PatchField>
void assignBCValue(GeometricField<Type, PatchField, volMesh>& field,
    const label patchi, const Field<NonDeduced<Type>>& value)
{
    fvPatchField<Type>& pf = field.boundaryFieldRef()[patchi];
    if (isA<zeroGradientFvPatchField<Type>>(pf) ||
        isA<emptyFvPatchField<Type>>(pf))
    {
        WarningInFunction
            << "Patch " << pf.patch().name() << " assignment skipped, due to its type."
            << endl;
        return;
    }

    // Size check
    if (pf.size() != value.size())
    {
        FatalErrorInFunction
            << "The size of the field given to assignBCValue is not equal to the size of the patch "
            << field.mesh().boundary()[patchi].name()
            << exit(FatalError);
    }

    if (isA<fixedGradientFvPatchField<Type>>(pf))
    {
        FatalErrorInFunction
            << "The patch " << pf.patch().name() << " is a fixedGradient (or derived) type. "
            << "You tried to assign a value with assignBCValue, which is not allowed. "
            << "If you want to assign a gradient, use assignBCGradient instead."
            << exit(FatalError);
    } else if (isA<mixedFvPatchField<Type>>(pf))
    {
        // Cast the possibly derived patch field to mixedFvPatchField to access the refValue
        refCast<mixedFvPatchField<Type>>(pf).refValue() = value;
        pf == value;
    }

    else
    {
        assignPatchValue(field, patchi, value);
    }
}

// Explicit template instantiations for assignBCValue.
template void assignBCValue(GeometricField<scalar, fvPatchField, volMesh>& field,
    const label patchi, const Field<scalar>& value);
template void assignBCValue(GeometricField<vector, fvPatchField, volMesh>& field,
    const label patchi, const Field<vector>& value);
template void assignBCValue(GeometricField<tensor, fvPatchField, volMesh>& field,
    const label patchi, const Field<tensor>& value);


template <class Type, template <class> class PatchField>
void assignBCValue(GeometricField<Type, PatchField, volMesh>& field,
    const label patchi, const Eigen::Ref<const Eigen::VectorXd>& value)
{
    assignBCValue(field, patchi, eigenToField<Type>(value, field.boundaryField()[patchi].size()));
}

// Explicit template instantiations for assignBCValue with Eigen vector.
template void assignBCValue(GeometricField<scalar, fvPatchField, volMesh>& field,
    const label patchi, const Eigen::Ref<const Eigen::VectorXd>& value);
template void assignBCValue(GeometricField<vector, fvPatchField, volMesh>& field,
    const label patchi, const Eigen::Ref<const Eigen::VectorXd>& value);
template void assignBCValue(GeometricField<tensor, fvPatchField, volMesh>& field,
    const label patchi, const Eigen::Ref<const Eigen::VectorXd>& value);


template <class Type, template <class> class PatchField>
void assignBCValue(GeometricField<Type, PatchField, volMesh>& field,
    const label patchi, const NonDeduced<Type>& value)
{
    const Field<Type> value_field(field.boundaryField()[patchi].size(), value);
    assignBCValue(field, patchi, value_field);
}

// Explicit template instantiations for assignBCValue with NonDeduced
template void assignBCValue(GeometricField<scalar, fvPatchField, volMesh>& field,
    const label patchi, const NonDeduced<scalar>& value);
template void assignBCValue(GeometricField<vector, fvPatchField, volMesh>& field,
    const label patchi, const NonDeduced<vector>& value);
template void assignBCValue(GeometricField<tensor, fvPatchField, volMesh>& field,
    const label patchi, const NonDeduced<tensor>& value);


template <class Type, template <class> class PatchField>
void assignBCGradient(GeometricField<Type, PatchField, volMesh>& field,
    const label patchi, const Field<NonDeduced<Type>>& grads)
{
    fvPatchField<Type>& pf = field.boundaryFieldRef()[patchi];
    // Size check
    if (pf.size() != grads.size())
    {
        FatalErrorInFunction
            << "The size of the field given to assignBCGradient is not equal to the size of the patch "
            << field.mesh().boundary()[patchi].name()
            << exit(FatalError);
    }
    if (isA<fixedGradientFvPatchField<Type>>(pf))
    {
        setGradient(refCast<fixedGradientFvPatchField<Type>>(pf), grads);
    } else if (isA<mixedFvPatchField<Type>>(pf))
    {
        refCast<mixedFvPatchField<Type>>(pf).refGrad() = grads;
    } else
    {
        FatalErrorInFunction
            << "The patch " << pf.patch().name() << " is not a fixedGradient (or derived) type. "
            << "You tried to assign a gradient with assignBCGradient, which is not allowed. "
            << "If you want to assign a value, use assignBCValue instead."
            << exit(FatalError);
    }
}

// Explicit template instantiations for assignBCGradient
template void assignBCGradient(GeometricField<scalar, fvPatchField, volMesh>& field,
    const label patchi, const Field<scalar>& grads);
template void assignBCGradient(GeometricField<vector, fvPatchField, volMesh>& field,
    const label patchi, const Field<vector>& grads);
template void assignBCGradient(GeometricField<tensor, fvPatchField, volMesh>& field,
    const label patchi, const Field<tensor>& grads);

template <class Type, template <class> class PatchField>
void assignBCGradient(GeometricField<Type, PatchField, volMesh>& field,
    const label patchi, const Eigen::Ref<const Eigen::VectorXd>& grads)
{
    assignBCGradient(field, patchi, eigenToField<Type>(grads, field.boundaryField()[patchi].size()));
}

// Explicit template instantiations for assignBCGradient with Eigen vector. Just volume and surface meshes.
template void assignBCGradient(GeometricField<scalar, fvPatchField, volMesh>& field,
    const label patchi, const Eigen::Ref<const Eigen::VectorXd>& grads);
template void assignBCGradient(GeometricField<vector, fvPatchField, volMesh>& field,
    const label patchi, const Eigen::Ref<const Eigen::VectorXd>& grads);
template void assignBCGradient(GeometricField<tensor, fvPatchField, volMesh>& field,
    const label patchi, const Eigen::Ref<const Eigen::VectorXd>& grads);

template <class Type, template <class> class PatchField>
void assignBCGradient(GeometricField<Type, PatchField, volMesh>& field,
    const label patchi, const NonDeduced<Type>& grad)
{
    const Field<Type> grad_field(field.boundaryField()[patchi].size(), grad);
    assignBCGradient(field, patchi, grad_field);
}

template void assignBCGradient(GeometricField<scalar, fvPatchField, volMesh>& field,
    const label patchi, const NonDeduced<scalar>& grad);
template void assignBCGradient(GeometricField<vector, fvPatchField, volMesh>& field,
    const label patchi, const NonDeduced<vector>& grad);
template void assignBCGradient(GeometricField<tensor, fvPatchField, volMesh>& field,
    const label patchi, const NonDeduced<tensor>& grad);

template <class Type, template <class> class PatchField>
void assignHomogeneousBC(GeometricField<Type, PatchField, volMesh>& field,
    const label patchi)
{
    fvPatchField<Type>& pf = field.boundaryFieldRef()[patchi];
    const Type zero = pTraits<Type>::zero;

    if (isA<fixedGradientFvPatchField<Type>>(pf))
    {
        assignBCGradient(field, patchi, zero);
    } else if (isA<mixedFvPatchField<Type>>(pf))
    {
        assignBCValue(field, patchi, zero);
        refCast<mixedFvPatchField<Type>>(pf).refGrad() = zero;
    } else if (isA<fixedValueFvPatchField<Type>>(pf)
               || isA<calculatedFvPatchField<Type>>(pf))
    {
        assignBCValue(field, patchi, zero);
    }
    // zeroGradient, coupled and constraint patches have nothing to set
}

template void assignHomogeneousBC(GeometricField<scalar, fvPatchField, volMesh>& field,
    const label patchi);
template void assignHomogeneousBC(GeometricField<vector, fvPatchField, volMesh>& field,
    const label patchi);
template void assignHomogeneousBC(GeometricField<tensor, fvPatchField, volMesh>& field,
    const label patchi);

template <class Type, template <class> class PatchField>
void assignBC(GeometricField<Type, PatchField, volMesh>& field,
    const label patchi, const NonDeduced<Type>& value)
{
    WarningInFunction
        << "assignBC is deprecated and will be removed: use assignBCValue, "
        << "assignBCGradient or assignPatchValue instead (field "
        << field.name() << ", patch " << field.mesh().boundary()[patchi].name()
        << ")" << endl;

    if (isA<fixedGradientFvPatchField<Type>>(field.boundaryField()[patchi]))
    {
        assignBCGradient(field, patchi, value);
    }
    else
    {
        assignBCValue(field, patchi, value);
    }
}

template void assignBC(GeometricField<scalar, fvPatchField, volMesh>& field,
    const label patchi, const NonDeduced<scalar>& value);
template void assignBC(GeometricField<vector, fvPatchField, volMesh>& field,
    const label patchi, const NonDeduced<vector>& value);
template void assignBC(GeometricField<tensor, fvPatchField, volMesh>& field,
    const label patchi, const NonDeduced<tensor>& value);

template<typename Type>
void changeNeumann2Dirichlet(GeometricField<Type, fvPatchField, volMesh>&
                             field,
                             Type& value)
{
    forAll(field.mesh().boundary(), i)
    {
        if (field.boundaryField()[i].type() == "zeroGradient" ||
                field.boundaryField()[i].type() ==  "fixedGradient")
        {
            ITHACAutilities::changeBCtype(field, "fixedValue", i);
            assignBCValue(field, i, value);
        }
    }
}

template void changeNeumann2Dirichlet(
    GeometricField<scalar, fvPatchField, volMesh>& field, scalar& value);
template void changeNeumann2Dirichlet(
    GeometricField<vector, fvPatchField, volMesh>& field, vector& value);

template<typename Type>
void assignZeroDirichlet(GeometricField<Type, fvPatchField, volMesh>& field)
{
    Type v = pTraits<Type>::zero;
    assignIF(field, v);
    forAll(field.mesh().boundary(), i)
    {
        if (field.boundaryField()[i].type() == "fixedValue")
        {
            assignBCValue(field, i, v);
        }
    }
    changeNeumann2Dirichlet(field, v);
}

template void assignZeroDirichlet(
    GeometricField<vector, fvPatchField, volMesh>& field);
template void assignZeroDirichlet(
    GeometricField<scalar, fvPatchField, volMesh>& field);

template<typename Type>
void setBoxToValue(GeometricField<Type, fvPatchField, volMesh>& field,
                   Eigen::MatrixXd Box, Type value)
{
    M_Assert(Box.rows() == 2
             && Box.cols() == 3,
             "The box must be a 2*3 matrix shaped in this way: \nBox = \t|x0, y0, z0|\n\t|x1, yi, z1|\n");

    for (label i = 0; i < field.internalField().size(); i++)
    {
        auto cx = field.mesh().C()[i].component(vector::X);
        auto cy = field.mesh().C()[i].component(vector::Y);
        auto cz = field.mesh().C()[i].component(vector::Z);

        if (cx >= Box(0, 0) && cy >= Box(0, 1) && cz >= Box(0, 2) && cx <= Box(1, 0)
                && cy <= Box(1, 1) && cz <= Box(1, 2) )
        {
            field.ref()[i] = value;
        }
    }

    for (label i = 0; i < field.boundaryField().size(); i++)
    {
        for (label j = 0; j < field.boundaryField()[i].size(); j++)
        {
            if (field.boundaryField()[i].type() == "fixedValue"
                    || field.boundaryField()[i].type() == "calculated")
            {
                auto cx = field.mesh().C().boundaryField()[i][j][0];
                auto cy = field.mesh().C().boundaryField()[i][j][1];
                auto cz = field.mesh().C().boundaryField()[i][j][2];

                if (cx >= Box(0, 0) && cy >= Box(0, 1) && cz >= Box(0, 2) && cx <= Box(1, 0)
                        && cy <= Box(1, 1) && cz <= Box(1, 2) )
                {
                    field.boundaryFieldRef()[i][j] = value;
                }
            }
        }
    }
}

template void setBoxToValue(GeometricField<scalar, fvPatchField, volMesh>&
                            field, Eigen::MatrixXd Box, scalar value);
template void setBoxToValue(GeometricField<vector, fvPatchField, volMesh>&
                            field, Eigen::MatrixXd Box, vector value);

template<typename Type>
void setIndices2Value(labelList& ind2set, List<Type>& value2set,
                      labelList& movingIDS, List<Type>& originalList)
{
    M_Assert(ind2set.size() == value2set.size(),
             "The size of the indices must be equal to the size of the values list");
    M_Assert(originalList.size() >= value2set.size(),
             "The size of the original list of values must be bigger than the size of the list of values you want to set");
    labelList ind_ok(ind2set);

    for (label i = 0; i < ind2set.size(); i++)
    {
        for (label k = 0; k < movingIDS.size(); k++)
        {
            if (ind2set[i] == movingIDS[k])
            {
                ind_ok[i] = k;
                break;
            }
        }
    }

    for (label i = 0; i < ind2set.size(); i++)
    {
        originalList[ind_ok[i]] = value2set[i];
    }
}

template void setIndices2Value(labelList& ind2set, List<scalar>& value2set,
                               labelList& movingIDS, List<scalar>& originalList);
template void setIndices2Value(labelList& ind2set, List<vector>& value2set,
                               labelList& movingIDS, List<vector>& originalList);

template<class Type>
void changeBCtype(
    GeometricField<Type, fvPatchField, volMesh>& field, word BCtype,
    label BC_ind)
{
    field.boundaryFieldRef().set(BC_ind, fvPatchField<Type>::New(BCtype,
            field.mesh().boundary()[BC_ind], field));
}

template void changeBCtype<scalar>
(GeometricField<scalar, fvPatchField, volMesh>& field, word BCtype,
 label BC_ind);
template void changeBCtype<vector>
(GeometricField<vector, fvPatchField, volMesh>& field, word BCtype,
 label BC_ind);

template<typename Type>
void assignMixedBC(
    GeometricField<Type, fvPatchField, volMesh>& field, label BC_ind,
    List<Type>& value, List<Type>& grad, List<scalar>& valueFrac)
{
    std::string message = "Patch is NOT mixed. It is of type: " +
                          field.boundaryField()[BC_ind].type();
    M_Assert(field.boundaryField()[BC_ind].type() == "mixed", message.c_str());

    if (field.boundaryField()[BC_ind].type() == "mixed")
    {
        mixedFvPatchField<Type>& Tpatch =
            refCast<mixedFvPatchField<Type >> (field.boundaryFieldRef()[BC_ind]);
        Field<Type>& valueTpatch = Tpatch.refValue();
        Field<Type>& gradTpatch = Tpatch.refGrad();
        Field<scalar>& valueFracTpatch = Tpatch.valueFraction();
        valueTpatch = value;
        gradTpatch = grad;
        valueFracTpatch = valueFrac;
    }
}

template void assignMixedBC<scalar>(
    GeometricField<scalar, fvPatchField, volMesh>& field, label BC_ind,
    List<scalar>& value, List<scalar>& grad, List<scalar>& valueFrac);

template void assignMixedBC<vector>(
    GeometricField<vector, fvPatchField, volMesh>& field, label BC_ind,
    List<vector>& value, List<vector>& grad, List<scalar>& valueFrac);

template<typename T>
void setToZero(T& f1)
{
    multField(f1, 0.0);
}
template void setToZero(volScalarField& f1);
template void setToZero(volVectorField& f1);
template void setToZero(volTensorField& f1);


}
