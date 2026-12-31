use crate::{Binary, Config, Mse};
use numpy::{
    IntoPyArray, PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};
use std::path::Path;

fn invalid(e: String) -> PyErr {
    PyValueError::new_err(e)
}
fn xview<'a>(x: &'a PyReadonlyArray2<'_, f64>) -> PyResult<ndarray::ArrayView2<'a, f64>> {
    if !x.is_c_contiguous() || !x.data().is_aligned() {
        return Err(invalid("expected aligned contiguous matrix".into()));
    }
    Ok(x.as_array())
}
fn yview<'a>(y: &'a PyReadonlyArray1<'_, f64>) -> PyResult<ndarray::ArrayView1<'a, f64>> {
    if !y.is_c_contiguous() || !y.data().is_aligned() {
        return Err(invalid("expected aligned contiguous targets".into()));
    }
    Ok(y.as_array())
}

fn unit(value: &Bound<'_, PyAny>) -> PyResult<f64> {
    use pyo3::types::{PyFloat, PyInt};
    if !(value.is_exact_instance_of::<PyInt>() || value.is_exact_instance_of::<PyFloat>()) {
        return Err(invalid("weight must be a numeric unit scalar".into()));
    }
    value.extract()
}

macro_rules! interface {
($name:ident,$kind:ty,$split:literal,$($extra:item),*)=>{
#[pyclass(module="drb_rs._native")]
struct $name{inner:$kind}

#[pymethods]
impl $name{
#[new]
#[pyo3(signature=(n_estimators=1000,learning_rate=0.05,max_depth=6,min_samples_split=$split,min_child_weight=1.0,reg_lambda=1.0,gamma=0.0,subsample=0.8,colsample_bytree=0.8,scale_pos_weight=1.0,random_seed=None,*,objective=None))]
fn new(n_estimators:usize,learning_rate:f64,max_depth:usize,min_samples_split:usize,min_child_weight:f64,reg_lambda:f64,gamma:f64,subsample:f64,colsample_bytree:f64,#[pyo3(from_py_with=unit)] scale_pos_weight:f64,random_seed:Option<u64>,objective:Option<&str>)->PyResult<Self>{
if !<$kind>::accepts(objective){return Err(invalid("explicit supported objective required".into()))}

let config=Config{n_estimators,learning_rate,max_depth,min_samples_split,min_child_weight,reg_lambda,gamma,subsample,colsample_bytree,scale_pos_weight,random_seed};
Ok(Self{inner:<$kind>::new(config).map_err(invalid)?})
}
#[pyo3(signature=(x,y,x_val=None,y_val=None,verbose=false))]
fn fit(&mut self,x:PyReadonlyArray2<f64>,y:PyReadonlyArray1<f64>,x_val:Option<PyReadonlyArray2<f64>>,y_val:Option<PyReadonlyArray1<f64>>,verbose:bool)->PyResult<()>{
let v=match (&x_val,&y_val){
(None,None)=>None,(Some(a),Some(b))=>Some((xview(a)?,yview(b)?)),
_=>return Err(invalid("validation requires both arrays".into()))
};
self.inner.fit(xview(&x)?,yview(&y)?,v,verbose).map_err(invalid)
}
#[getter]
fn is_fitted(&self)->bool{self.inner.count().is_ok()}
fn get_n_trees(&self)->PyResult<usize>{self.inner.count().map_err(invalid)}
fn get_feature_importance<'py>(&self,py:Python<'py>)->PyResult<Bound<'py,PyArray1<f64>>>{
Ok(PyArray1::from_vec(py,self.inner.importance().map_err(invalid)?))
}
fn to_json(&self)->PyResult<String>{self.inner.to_json().map_err(invalid)}
fn to_bytes<'py>(&self,py:Python<'py>)->PyResult<Bound<'py,PyBytes>>{Ok(PyBytes::new(py,self.to_json()?.as_bytes()))}
#[staticmethod]
fn from_bytes(data:&[u8])->PyResult<Self>{Ok(Self{inner:<$kind>::from_bytes(data).map_err(invalid)?})}
#[staticmethod]
fn from_json(json_str:&str)->PyResult<Self>{Self::from_bytes(json_str.as_bytes())}
fn restore(&mut self,data:&[u8])->PyResult<()>{self.inner.restore(data).map_err(invalid)}
fn save(&self,path:&str)->PyResult<()>{self.inner.save(Path::new(path)).map_err(invalid)}
#[staticmethod]
fn load(path:&str)->PyResult<Self>{Ok(Self{inner:<$kind>::load(Path::new(path)).map_err(invalid)?})}
fn __reduce__<'py>(&self,py:Python<'py>)->PyResult<(Bound<'py,PyAny>,(Bound<'py,PyBytes>,))>{
Ok((py.get_type::<Self>().getattr("from_bytes")?,(self.to_bytes(py)?,)))
}
$($extra)*
}
}
}
interface!(
    DRBClassifier,
    Binary,
    20,
    fn predict_proba<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(self
            .inner
            .predict_proba(xview(&x)?)
            .map_err(invalid)?
            .into_pyarray(py))
    },
    #[pyo3(signature=(x,threshold=0.5))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<f64>,
        threshold: f64,
    ) -> PyResult<Bound<'py, PyArray1<i32>>> {
        if !(0.0..=1.0).contains(&threshold) {
            return Err(invalid("invalid threshold".into()));
        }
        Ok(self
            .inner
            .predict_proba(xview(&x)?)
            .map_err(invalid)?
            .mapv(|v| i32::from(v >= threshold))
            .into_pyarray(py))
    }
);
interface!(
    DRBRegressor,
    Mse,
    100,
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(self
            .inner
            .predict(xview(&x)?)
            .map_err(invalid)?
            .into_pyarray(py))
    }
);
#[pymodule(gil_used = true)]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<DRBClassifier>()?;
    m.add_class::<DRBRegressor>()?;
    m.add("RESTRICTED_V1", true)?;
    Ok(())
}
