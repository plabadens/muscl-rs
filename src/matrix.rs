use std::ops::{Add, Index, IndexMut, Mul};
use std::vec::Vec;

/// A row-major 2D matrix with generic elements
///
/// Optimized for element-wise operations.
#[derive(Clone, Debug)]
pub struct Matrix<T> {
    nrows: usize,
    ncols: usize,
    data: Vec<T>,
}

impl<T> Matrix<T> {
    pub fn new(nrows: usize, ncols: usize) -> Self
    where
        T: Default + Clone,
    {
        Matrix {
            nrows,
            ncols,
            data: vec![T::default(); nrows * ncols],
        }
    }

    pub fn nrows(&self) -> usize {
        self.nrows
    }

    pub fn ncols(&self) -> usize {
        self.ncols
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.nrows, self.ncols)
    }

    pub fn iter(&self) -> std::slice::Iter<'_, T> {
        self.data.iter()
    }

    pub fn iter_mut(&mut self) -> std::slice::IterMut<'_, T> {
        self.data.iter_mut()
    }

    #[inline]
    fn idx(&self, row: usize, col: usize) -> usize {
        row * self.ncols + col // row-major
    }
}

impl<T: Default + Clone> Matrix<T> {
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        Matrix {
            nrows,
            ncols,
            data: vec![T::default(); nrows * ncols],
        }
    }

    pub fn full(nrows: usize, ncols: usize, value: T) -> Self {
        Matrix {
            nrows,
            ncols,
            data: vec![value; nrows * ncols],
        }
    }
}

impl<T> Index<(usize, usize)> for Matrix<T> {
    type Output = T;

    fn index(&self, index: (usize, usize)) -> &Self::Output {
        let (row, col) = index;
        let i = self.idx(row, col);
        &self.data[i]
    }
}

impl<T> IndexMut<(usize, usize)> for Matrix<T> {
    fn index_mut(&mut self, index: (usize, usize)) -> &mut Self::Output {
        let (row, col) = index;
        let i = self.idx(row, col);
        &mut self.data[i]
    }
}

impl<T> IntoIterator for Matrix<T> {
    type Item = T;
    type IntoIter = std::vec::IntoIter<T>;

    fn into_iter(self) -> Self::IntoIter {
        self.data.into_iter()
    }
}

fn elementwise_binary_op<T, F>(a: &Matrix<T>, b: &Matrix<T>, op: F) -> Matrix<T>
where
    F: Fn(&T, &T) -> T,
{
    debug_assert_eq!(a.nrows, b.nrows);
    debug_assert_eq!(a.ncols, b.ncols);

    let data = a.data.iter().zip(&b.data).map(|(x, y)| op(x, y)).collect();

    Matrix {
        nrows: a.nrows,
        ncols: a.ncols,
        data,
    }
}

fn elementwise_binary_op_owned<T, F>(a: Matrix<T>, b: Matrix<T>, op: F) -> Matrix<T>
where
    F: Fn(T, T) -> T,
{
    debug_assert_eq!(a.nrows, b.nrows);
    debug_assert_eq!(a.ncols, b.ncols);

    let data = a
        .data
        .into_iter()
        .zip(b.data)
        .map(|(x, y)| op(x, y))
        .collect();

    Matrix {
        nrows: a.nrows,
        ncols: a.ncols,
        data,
    }
}

fn scalar_binary_op<T, F>(a: &Matrix<T>, scalar: &T, op: F) -> Matrix<T>
where
    F: Fn(&T, &T) -> T,
{
    let data = a.data.iter().map(|x| op(x, scalar)).collect();

    Matrix {
        nrows: a.nrows,
        ncols: a.ncols,
        data,
    }
}

impl<T> Add<T> for &Matrix<T>
where
    for<'a> &'a T: Add<Output = T>,
{
    type Output = Matrix<T>;

    /// Scalar addition of a matrix and a scalar
    fn add(self, rhs: T) -> Self::Output {
        scalar_binary_op(self, &rhs, |a, b| a + b)
    }
}

impl<T> Mul<T> for &Matrix<T>
where
    for<'a> &'a T: Mul<Output = T>,
{
    type Output = Matrix<T>;

    /// Scalar multiplication of a matrix and a scalar
    fn mul(self, rhs: T) -> Self::Output {
        scalar_binary_op(self, &rhs, |a, b| a * b)
    }
}

impl<T> Add for &Matrix<T>
where
    for<'a> &'a T: Add<Output = T>,
{
    type Output = Matrix<T>;

    /// Element-wise addition of two matrix references
    fn add(self, rhs: &Matrix<T>) -> Self::Output {
        elementwise_binary_op(self, rhs, |a, b| a + b)
    }
}

impl<T> Add for Matrix<T>
where
    T: Add<Output = T>,
{
    type Output = Matrix<T>;

    /// Element-wise addition of two owned matrices
    fn add(self, rhs: Matrix<T>) -> Self::Output {
        elementwise_binary_op_owned(self, rhs, |a, b| a + b)
    }
}

impl<T> Mul for &Matrix<T>
where
    for<'a> &'a T: Mul<Output = T>,
{
    type Output = Matrix<T>;

    /// Element-wise multiplication of two matrix references
    fn mul(self, rhs: &Matrix<T>) -> Self::Output {
        elementwise_binary_op(self, rhs, |a, b| a * b)
    }
}

impl<T> Mul for Matrix<T>
where
    T: Mul<Output = T>,
{
    type Output = Matrix<T>;

    /// Element-wise multiplication of two owned matrices
    fn mul(self, rhs: Matrix<T>) -> Self::Output {
        elementwise_binary_op_owned(self, rhs, |a, b| a * b)
    }
}
