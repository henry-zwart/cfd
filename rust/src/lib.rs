use ndarray::{s, Array1, ArrayBase, Dim, OwnedRepr};
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;
use symbolica::{atom::AtomCore, evaluate::FunctionMap, parse, symbol};

pub fn add(left: u64, right: u64) -> u64 {
    left + right
}

#[pyclass]
pub struct LinearConvection1d {
    #[pyo3(get)]
    pub nx: usize,

    #[pyo3(get)]
    pub width: f64,

    #[pyo3(get)]
    pub dx: f64,

    #[pyo3(get)]
    pub c: f64,

    pub state: ArrayBase<OwnedRepr<f64>, Dim<[usize; 1]>>,
}

#[pymethods]
impl LinearConvection1d {
    #[new]
    pub fn new(nx: usize, width: f64, c: f64, one_range: (f64, f64)) -> Self {
        let dx = width / (nx as f64 - 1.0);
        let mut state = Array1::ones(nx);
        let (start, stop) = one_range;
        state
            .slice_mut(s![(start / dx) as usize..(stop / dx + 1.0) as usize])
            .fill(2.);

        Self {
            nx,
            width,
            dx,
            c,
            state,
        }
    }

    pub fn simulate(&mut self, nt: usize) {
        let dt = self.dx / (2.0 * self.c);
        for _ in 0..nt {
            self.update(dt);
        }
    }

    pub fn update(&mut self, dt: f64) {
        let state_n = self.state.clone();
        for i in 1..self.nx {
            self.state[i] = state_n[i] - self.c * dt / self.dx * (state_n[i] - state_n[i - 1]);
        }
    }

    #[getter]
    fn state<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.state.clone().into_pyarray(py)
    }
}

#[pyclass]
pub struct NonLinearConvection1d {
    #[pyo3(get)]
    pub nx: usize,

    #[pyo3(get)]
    pub width: f64,

    #[pyo3(get)]
    pub dx: f64,

    pub state: ArrayBase<OwnedRepr<f64>, Dim<[usize; 1]>>,
}

#[pymethods]
impl NonLinearConvection1d {
    #[new]
    pub fn new(nx: usize, width: f64, one_range: (f64, f64)) -> Self {
        let dx = width / (nx as f64 - 1.0);
        let mut state = Array1::ones(nx);
        let (start, stop) = one_range;
        state
            .slice_mut(s![(start / dx) as usize..(stop / dx + 1.0) as usize])
            .fill(2.);

        Self {
            nx,
            width,
            dx,
            state,
        }
    }

    pub fn simulate(&mut self, nt: usize, dt: f64) {
        for _ in 0..nt {
            self.update(dt);
        }
    }

    pub fn update(&mut self, dt: f64) {
        let state_n = self.state.clone();
        for i in 1..self.nx {
            self.state[i] = state_n[i] - state_n[i] * dt / self.dx * (state_n[i] - state_n[i - 1]);
        }
    }

    #[getter]
    fn state<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.state.clone().into_pyarray(py)
    }
}

#[pyclass]
pub struct Diffusion1d {
    #[pyo3(get)]
    pub nx: usize,

    #[pyo3(get)]
    pub width: f64,

    #[pyo3(get)]
    pub dx: f64,

    #[pyo3(get)]
    pub nu: f64,

    pub state: ArrayBase<OwnedRepr<f64>, Dim<[usize; 1]>>,
}

#[pymethods]
impl Diffusion1d {
    #[new]
    pub fn new(nx: usize, width: f64, nu: f64, one_range: (f64, f64)) -> Self {
        let dx = width / (nx as f64 - 1.0);
        let mut state = Array1::ones(nx);
        let (start, stop) = one_range;
        state
            .slice_mut(s![(start / dx) as usize..(stop / dx + 1.0) as usize])
            .fill(2.);

        Self {
            nx,
            width,
            dx,
            nu,
            state,
        }
    }

    pub fn simulate(&mut self, nt: usize) {
        let dt = 0.2 * self.dx.powi(2) / self.nu;
        for _ in 0..nt {
            self.update(dt);
        }
    }

    pub fn update(&mut self, dt: f64) {
        let state_n = self.state.clone();
        for i in 1..(self.nx - 1) {
            self.state[i] = state_n[i]
                + self.nu * dt / self.dx.powi(2)
                    * (state_n[i - 1] - 2.0 * state_n[i] + state_n[i + 1]);
        }
    }

    #[getter]
    fn state<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.state.clone().into_pyarray(py)
    }
}

#[pyfunction]
fn compute_phi() {
    let u = parse!("-((2*nu)/phi) * phi_prime_x + 4").unwrap();
    let phi =
        parse!("exp((-(x-4*t)^2)/(4*nu*(t+1))) + exp((-(x - 4*t - 2*pi)^2)/(4*nu*(t+1)))").unwrap();
    let phi_prime_x = phi.derivative(symbol!("x"));

    let mut fn_map = FunctionMap::new();
    fn_map
        .add_function(
            symbol!("phi"),
            "phi".to_string(),
            vec![symbol!("x"), symbol!("t"), symbol!("nu")],
            phi,
        )
        .unwrap();
    fn_map
        .add_function(
            symbol!("phi_prime_x"),
            "phi_prime_x".to_string(),
            vec![symbol!("x"), symbol!("t"), symbol!("nu")],
            phi_prime_x,
        )
        .unwrap();
    //let params = vec![parse!("")]
    println!("d/dx {} = {}:", phi, diff_phi);
}

//#[pyclass]
//pub struct Burgers1d {
//    #[pyo3(get)]
//    pub nx: usize,
//
//    #[pyo3(get)]
//    pub width: f64,
//
//    #[pyo3(get)]
//    pub dx: f64,
//
//    #[pyo3(get)]
//    pub nu: f64,
//
//    pub state: ArrayBase<OwnedRepr<f64>, Dim<[usize; 1]>>,
//}
//
//#[pymethods]
//impl Burgers1d {
//    #[new]
//    pub fn new(nx: usize, width: f64, nu: f64, one_range: (f64, f64)) -> Self {
//        let dx = width / (nx as f64 - 1.0);
//        let mut state = Array1::ones(nx);
//        let (start, stop) = one_range;
//        state
//            .slice_mut(s![(start / dx) as usize..(stop / dx + 1.0) as usize])
//            .fill(2.);
//
//        Self {
//            nx,
//            width,
//            dx,
//            nu,
//            state,
//        }
//    }
//
//    pub fn simulate(&mut self, nt: usize) {
//        let dt = 0.2 * self.dx.powi(2) / self.nu;
//        for _ in 0..nt {
//            self.update(dt);
//        }
//    }
//
//    pub fn update(&mut self, dt: f64) {
//        let state_n = self.state.clone();
//        for i in 1..(self.nx - 1) {
//            self.state[i] = state_n[i]
//                + self.nu * dt / self.dx.powi(2)
//                    * (state_n[i - 1] - 2.0 * state_n[i] + state_n[i + 1]);
//        }
//    }
//
//    #[getter]
//    fn state<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
//        self.state.clone().into_pyarray(py)
//    }
//}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<LinearConvection1d>()?;
    m.add_class::<NonLinearConvection1d>()?;
    m.add_class::<Diffusion1d>()?;
    m.add_function(wrap_pyfunction!(compute_phi, m)?)?;
    Ok(())
}
