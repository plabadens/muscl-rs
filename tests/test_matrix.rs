#[cfg(test)]
mod tests {
    use muscl_rs::matrix::Matrix;

    #[test]
    fn test_matrix_creation() {
        let m: Matrix<f64> = Matrix::new(3, 4);
        assert_eq!(m.nrows(), 3);
        assert_eq!(m.ncols(), 4);
        assert_eq!(m.shape(), (3, 4));
    }

    #[test]
    fn test_matrix_zeros() {
        let m: Matrix<f64> = Matrix::zeros(2, 3);
        assert_eq!(m.nrows(), 2);
        assert_eq!(m.ncols(), 3);
        for val in m.iter() {
            assert_eq!(*val, 0.0);
        }
    }

    #[test]
    fn test_matrix_full() {
        let m = Matrix::full(2, 3, 5);
        assert_eq!(m.nrows(), 2);
        assert_eq!(m.ncols(), 3);
        for val in m.iter() {
            assert_eq!(*val, 5);
        }
    }

    #[test]
    fn test_matrix_indexing() {
        let mut m = Matrix::new(2, 2);
        m[(0, 0)] = 1.0;
        m[(0, 1)] = 2.0;
        m[(1, 0)] = 3.0;
        m[(1, 1)] = 4.0;

        assert_eq!(m[(0, 0)], 1.0);
        assert_eq!(m[(0, 1)], 2.0);
        assert_eq!(m[(1, 0)], 3.0);
        assert_eq!(m[(1, 1)], 4.0);
    }

    #[test]
    fn test_matrix_addition_ref() {
        let mut m1 = Matrix::new(2, 2);
        m1[(0, 0)] = 1.0;
        m1[(0, 1)] = 2.0;
        m1[(1, 0)] = 3.0;
        m1[(1, 1)] = 4.0;

        let mut m2 = Matrix::new(2, 2);
        m2[(0, 0)] = 5.0;
        m2[(0, 1)] = 6.0;
        m2[(1, 0)] = 7.0;
        m2[(1, 1)] = 8.0;

        let result = &m1 + &m2;
        assert_eq!(result[(0, 0)], 6.0);
        assert_eq!(result[(0, 1)], 8.0);
        assert_eq!(result[(1, 0)], 10.0);
        assert_eq!(result[(1, 1)], 12.0);
    }

    #[test]
    fn test_matrix_multiplication_ref() {
        let mut m1 = Matrix::new(2, 2);
        m1[(0, 0)] = 2.0;
        m1[(0, 1)] = 3.0;
        m1[(1, 0)] = 4.0;
        m1[(1, 1)] = 5.0;

        let mut m2 = Matrix::new(2, 2);
        m2[(0, 0)] = 1.0;
        m2[(0, 1)] = 2.0;
        m2[(1, 0)] = 3.0;
        m2[(1, 1)] = 4.0;

        let result = &m1 * &m2;
        assert_eq!(result[(0, 0)], 2.0);
        assert_eq!(result[(0, 1)], 6.0);
        assert_eq!(result[(1, 0)], 12.0);
        assert_eq!(result[(1, 1)], 20.0);
    }

    #[test]
    fn test_matrix_iter() {
        let m = Matrix::full(2, 2, 7);
        let sum: i32 = m.iter().sum();
        assert_eq!(sum, 28);
    }

    #[test]
    fn test_matrix_iter_mut() {
        let mut m = Matrix::full(2, 2, 1);
        for val in m.iter_mut() {
            *val *= 2;
        }
        assert_eq!(m[(0, 0)], 2);
        assert_eq!(m[(1, 1)], 2);
    }

    #[test]
    fn test_matrix_into_iter() {
        let m = Matrix::full(2, 2, 3);
        let sum: i32 = m.into_iter().sum();
        assert_eq!(sum, 12);
    }

    #[test]
    fn test_scalar_addition() {
        let mut m = Matrix::new(2, 2);
        m[(0, 0)] = 1.0;
        m[(0, 1)] = 2.0;
        m[(1, 0)] = 3.0;
        m[(1, 1)] = 4.0;

        let result = &m + 10.0;
        assert_eq!(result[(0, 0)], 11.0);
        assert_eq!(result[(0, 1)], 12.0);
        assert_eq!(result[(1, 0)], 13.0);
        assert_eq!(result[(1, 1)], 14.0);
    }

    #[test]
    fn test_scalar_addition_negative() {
        let mut m = Matrix::new(2, 2);
        m[(0, 0)] = 5.0;
        m[(0, 1)] = 10.0;
        m[(1, 0)] = 15.0;
        m[(1, 1)] = 20.0;

        let result = &m + (-5.0);
        assert_eq!(result[(0, 0)], 0.0);
        assert_eq!(result[(0, 1)], 5.0);
        assert_eq!(result[(1, 0)], 10.0);
        assert_eq!(result[(1, 1)], 15.0);
    }

    #[test]
    fn test_scalar_multiplication() {
        let mut m = Matrix::new(2, 2);
        m[(0, 0)] = 1.0;
        m[(0, 1)] = 2.0;
        m[(1, 0)] = 3.0;
        m[(1, 1)] = 4.0;

        let result = &m * 2.0;
        assert_eq!(result[(0, 0)], 2.0);
        assert_eq!(result[(0, 1)], 4.0);
        assert_eq!(result[(1, 0)], 6.0);
        assert_eq!(result[(1, 1)], 8.0);
    }

    #[test]
    fn test_scalar_multiplication_zero() {
        let mut m = Matrix::new(2, 2);
        m[(0, 0)] = 1.0;
        m[(0, 1)] = 2.0;
        m[(1, 0)] = 3.0;
        m[(1, 1)] = 4.0;

        let result = &m * 0.0;
        assert_eq!(result[(0, 0)], 0.0);
        assert_eq!(result[(0, 1)], 0.0);
        assert_eq!(result[(1, 0)], 0.0);
        assert_eq!(result[(1, 1)], 0.0);
    }

    #[test]
    fn test_scalar_multiplication_negative() {
        let mut m = Matrix::new(2, 2);
        m[(0, 0)] = 1.0;
        m[(0, 1)] = 2.0;
        m[(1, 0)] = 3.0;
        m[(1, 1)] = 4.0;

        let result = &m * (-1.0);
        assert_eq!(result[(0, 0)], -1.0);
        assert_eq!(result[(0, 1)], -2.0);
        assert_eq!(result[(1, 0)], -3.0);
        assert_eq!(result[(1, 1)], -4.0);
    }

    #[test]
    fn test_scalar_multiplication_fraction() {
        let mut m = Matrix::new(2, 2);
        m[(0, 0)] = 10.0;
        m[(0, 1)] = 20.0;
        m[(1, 0)] = 30.0;
        m[(1, 1)] = 40.0;

        let result = &m * 0.5;
        assert_eq!(result[(0, 0)], 5.0);
        assert_eq!(result[(0, 1)], 10.0);
        assert_eq!(result[(1, 0)], 15.0);
        assert_eq!(result[(1, 1)], 20.0);
    }

    #[test]
    fn test_scalar_operations_with_integers() {
        let mut m = Matrix::new(2, 2);
        m[(0, 0)] = 1;
        m[(0, 1)] = 2;
        m[(1, 0)] = 3;
        m[(1, 1)] = 4;

        let result_add = &m + 10;
        assert_eq!(result_add[(0, 0)], 11);
        assert_eq!(result_add[(1, 1)], 14);

        let result_mul = &m * 3;
        assert_eq!(result_mul[(0, 0)], 3);
        assert_eq!(result_mul[(1, 1)], 12);
    }

    #[test]
    fn test_scalar_operations_preserve_original() {
        let mut m = Matrix::new(2, 2);
        m[(0, 0)] = 1.0;
        m[(0, 1)] = 2.0;
        m[(1, 0)] = 3.0;
        m[(1, 1)] = 4.0;

        let _ = &m + 5.0;
        let _ = &m * 2.0;

        assert_eq!(m[(0, 0)], 1.0);
        assert_eq!(m[(0, 1)], 2.0);
        assert_eq!(m[(1, 0)], 3.0);
        assert_eq!(m[(1, 1)], 4.0);
    }

    #[test]
    fn test_matrix_division_ref() {
        let mut m1 = Matrix::new(2, 2);
        m1[(0, 0)] = 9.0;
        m1[(0, 1)] = 12.0;
        m1[(1, 0)] = 15.0;
        m1[(1, 1)] = 18.0;

        let mut m2 = Matrix::new(2, 2);
        m2[(0, 0)] = 3.0;
        m2[(0, 1)] = 4.0;
        m2[(1, 0)] = 5.0;
        m2[(1, 1)] = 6.0;

        let result = &m1 / &m2;
        assert_eq!(result[(0, 0)], 3.0);
        assert_eq!(result[(0, 1)], 3.0);
        assert_eq!(result[(1, 0)], 3.0);
        assert_eq!(result[(1, 1)], 3.0);
    }

    #[test]
    fn test_scalar_division_f64() {
        let mut m = Matrix::new(2, 2);
        m[(0, 0)] = 10.0;
        m[(0, 1)] = 20.0;
        m[(1, 0)] = 30.0;
        m[(1, 1)] = 40.0;

        let result = &m / 2.0;
        assert_eq!(result[(0, 0)], 5.0);
        assert_eq!(result[(0, 1)], 10.0);
        assert_eq!(result[(1, 0)], 15.0);
        assert_eq!(result[(1, 1)], 20.0);
    }

    #[test]
    fn test_scalar_division_negative() {
        let mut m = Matrix::new(2, 2);
        m[(0, 0)] = 8.0;
        m[(0, 1)] = -6.0;
        m[(1, 0)] = 4.0;
        m[(1, 1)] = -2.0;

        let result = &m / -2.0;
        assert_eq!(result[(0, 0)], -4.0);
        assert_eq!(result[(0, 1)], 3.0);
        assert_eq!(result[(1, 0)], -2.0);
        assert_eq!(result[(1, 1)], 1.0);
    }

    #[test]
    fn test_scalar_division_fraction() {
        let mut m = Matrix::new(2, 2);
        m[(0, 0)] = 5.0;
        m[(0, 1)] = 10.0;
        m[(1, 0)] = 15.0;
        m[(1, 1)] = 20.0;

        let result = &m / 0.5;
        assert_eq!(result[(0, 0)], 10.0);
        assert_eq!(result[(0, 1)], 20.0);
        assert_eq!(result[(1, 0)], 30.0);
        assert_eq!(result[(1, 1)], 40.0);
    }

    #[test]
    fn test_scalar_division_preserve_original() {
        let mut m = Matrix::new(2, 2);
        m[(0, 0)] = 9.0;
        m[(0, 1)] = 3.0;
        m[(1, 0)] = -6.0;
        m[(1, 1)] = 12.0;

        let _ = &m / 3.0;

        assert_eq!(m[(0, 0)], 9.0);
        assert_eq!(m[(0, 1)], 3.0);
        assert_eq!(m[(1, 0)], -6.0);
        assert_eq!(m[(1, 1)], 12.0);
    }
}
