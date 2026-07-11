use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

#[pyfunction]
#[pyo3(signature = (coordinates, dissimilarities, pair_weights=None))]
fn smacof_majorization<'py>(
    py: Python<'py>,
    coordinates: PyReadonlyArray2<'py, f64>,
    dissimilarities: PyReadonlyArray2<'py, f64>,
    pair_weights: Option<PyReadonlyArray2<'py, f64>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let x_shape = coordinates.shape();
    if x_shape.len() != 2 || x_shape[1] != 2 {
        return Err(PyValueError::new_err(
            "coordinates must have shape (n_samples, 2)",
        ));
    }
    let n = x_shape[0];
    if dissimilarities.shape() != [n, n]
        || pair_weights
            .as_ref()
            .is_some_and(|weights| weights.shape() != [n, n])
    {
        return Err(PyValueError::new_err(
            "dissimilarities and pair_weights must have shape (n_samples, n_samples)",
        ));
    }
    if !coordinates.is_c_contiguous()
        || !dissimilarities.is_c_contiguous()
        || pair_weights
            .as_ref()
            .is_some_and(|weights| !weights.is_c_contiguous())
    {
        return Err(PyValueError::new_err("all inputs must be C-contiguous"));
    }

    let x = coordinates.as_slice()?;
    let delta = dissimilarities.as_slice()?;
    let weights = pair_weights
        .as_ref()
        .map(PyReadonlyArray2::as_slice)
        .transpose()?;
    let rows: Vec<[f64; 2]> = py.allow_threads(|| {
        (0..n)
            .into_par_iter()
            .map(|i| {
                let xi0 = x[i * 2];
                let xi1 = x[i * 2 + 1];
                let mut rhs0 = 0.0;
                let mut rhs1 = 0.0;
                for j in 0..n {
                    if i == j {
                        continue;
                    }
                    let dx0 = xi0 - x[j * 2];
                    let dx1 = xi1 - x[j * 2 + 1];
                    let distance = (dx0 * dx0 + dx1 * dx1).sqrt();
                    let index = i * n + j;
                    let weight = weights.map_or(1.0, |values| values[index]);
                    let target = delta[index];
                    if distance > 1e-12 {
                        let ratio = weight * target / distance;
                        rhs0 += ratio * dx0;
                        rhs1 += ratio * dx1;
                    }
                }
                [rhs0, rhs1]
            })
            .collect()
    });

    let rhs: Vec<f64> = rows.into_iter().flatten().collect();
    let rhs = ndarray::Array2::from_shape_vec((n, 2), rhs)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(rhs.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (coordinates, dissimilarities, pair_weights=None))]
fn weighted_stress(
    py: Python<'_>,
    coordinates: PyReadonlyArray2<'_, f64>,
    dissimilarities: PyReadonlyArray2<'_, f64>,
    pair_weights: Option<PyReadonlyArray2<'_, f64>>,
) -> PyResult<f64> {
    let x_shape = coordinates.shape();
    if x_shape.len() != 2 || x_shape[1] != 2 {
        return Err(PyValueError::new_err(
            "coordinates must have shape (n_samples, 2)",
        ));
    }
    let n = x_shape[0];
    if dissimilarities.shape() != [n, n]
        || pair_weights
            .as_ref()
            .is_some_and(|weights| weights.shape() != [n, n])
    {
        return Err(PyValueError::new_err(
            "dissimilarities and pair_weights must have shape (n_samples, n_samples)",
        ));
    }
    if !coordinates.is_c_contiguous()
        || !dissimilarities.is_c_contiguous()
        || pair_weights
            .as_ref()
            .is_some_and(|weights| !weights.is_c_contiguous())
    {
        return Err(PyValueError::new_err("all inputs must be C-contiguous"));
    }

    let x = coordinates.as_slice()?;
    let delta = dissimilarities.as_slice()?;
    let weights = pair_weights
        .as_ref()
        .map(PyReadonlyArray2::as_slice)
        .transpose()?;
    Ok(py.allow_threads(|| {
        (0..n)
            .into_par_iter()
            .map(|i| {
                let mut stress = 0.0;
                for j in (i + 1)..n {
                    let dx0 = x[i * 2] - x[j * 2];
                    let dx1 = x[i * 2 + 1] - x[j * 2 + 1];
                    let distance = (dx0 * dx0 + dx1 * dx1).sqrt();
                    let index = i * n + j;
                    let residual = distance - delta[index];
                    stress += weights.map_or(1.0, |values| values[index]) * residual * residual;
                }
                stress
            })
            .sum()
    }))
}

#[pymodule]
fn _spatialdeform_rust(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(smacof_majorization, module)?)?;
    module.add_function(wrap_pyfunction!(weighted_stress, module)?)?;
    Ok(())
}
