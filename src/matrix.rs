use core::f32;
use std::ops::{Add, Div, Index, IndexMut, Mul, Sub};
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

    pub fn from_iter<I>(nrows: usize, ncols: usize, iter: I) -> Self
    where
        I: IntoIterator<Item = T>,
    {
        let data: Vec<T> = iter.into_iter().collect();
        assert_eq!(data.len(), nrows * ncols);

        Matrix { nrows, ncols, data }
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

impl<T> Sub<T> for &Matrix<T>
where
    for<'a> &'a T: Sub<Output = T>,
{
    type Output = Matrix<T>;

    /// Scalar subtraction of a scalar from a matrix
    fn sub(self, rhs: T) -> Self::Output {
        scalar_binary_op(self, &rhs, |a, b| a - b)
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

impl<T> Div<T> for &Matrix<T>
where
    for<'a> &'a T: Div<Output = T>,
{
    type Output = Matrix<T>;

    /// Scalar division of a matrix by a scalar
    fn div(self, rhs: T) -> Self::Output {
        scalar_binary_op(self, &rhs, |a, b| a / b)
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

impl<T> Sub for &Matrix<T>
where
    for<'a> &'a T: Sub<Output = T>,
{
    type Output = Matrix<T>;

    /// Element-wise subtraction of two matrix references
    fn sub(self, rhs: &Matrix<T>) -> Self::Output {
        elementwise_binary_op(self, rhs, |a, b| a - b)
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

impl<T> Div for &Matrix<T>
where
    for<'a> &'a T: Div<Output = T>,
{
    type Output = Matrix<T>;

    /// Element-wise division of two matrix references
    fn div(self, rhs: &Matrix<T>) -> Self::Output {
        elementwise_binary_op(self, rhs, |a, b| a / b)
    }
}

impl Matrix<f32> {
    pub fn abs(&self) -> Matrix<f32> {
        Matrix::from_iter(self.nrows, self.ncols, self.data.iter().map(|x| x.abs()))
    }

    pub fn max(&self) -> f32 {
        self.data
            .iter()
            .cloned()
            .fold(f32::NEG_INFINITY, |a, b| a.max(b))
    }
}

impl Matrix<f64> {
    pub fn abs(&self) -> Matrix<f64> {
        Matrix::from_iter(self.nrows, self.ncols, self.data.iter().map(|x| x.abs()))
    }

    pub fn max(&self) -> f64 {
        self.data
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, |a, b| a.max(b))
    }
}

pub trait ToMatrixExt<T>: Iterator<Item = T> + Sized {
    fn to_matrix(self, nrows: usize, ncols: usize) -> Matrix<T>;
}

impl<I, T> ToMatrixExt<T> for I
where
    I: Iterator<Item = T>,
{
    fn to_matrix(self, nrows: usize, ncols: usize) -> Matrix<T> {
        let data: Vec<T> = self.collect();
        assert_eq!(data.len(), nrows * ncols);
        Matrix { nrows, ncols, data }
    }
}
