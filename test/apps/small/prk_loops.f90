! The loops of the Parallel Research Kernels (nstream, dgemm, transpose,
! stencil), with the arrays as explicit-shape arguments
program prk_loops
  implicit none
  integer, parameter :: n = 12, r = 2
  double precision :: a(n,n), b(n,n), c(n,n), w(-r:r,-r:r)
  integer :: i, j
  do j = 1, n
    do i = 1, n
      a(i,j) = i + 0.5d0*j; b(i,j) = i*j; c(i,j) = i - j
    end do
  end do
  do j = -r, r
    do i = -r, r
      w(i,j) = i + 7*j
    end do
  end do
!$omp target data map(tofrom: a,b,c) map(to: w)
  do i = 1, 2
    call nstream(a, b, c, n*n)
    call dgemm(a, b, c, n)
    call transpose(a, b, n)
    call star(a, b, w, n)
    call grid(a, b, w, n)
  end do
!$omp end target data
  print '(4es24.15)', a, b, c
contains
  subroutine nstream(a, b, c, n)
    integer :: n, i
    double precision :: a(n), b(n), c(n)
!$omp target teams distribute parallel do simd
    do i = 1, n
      a(i) = a(i) + b(i) + 3*c(i)
    end do
  end subroutine
  subroutine dgemm(a, b, c, n)
    integer :: n, i, j, k
    double precision :: a(n,n), b(n,n), c(n,n)
!$omp target teams distribute parallel do simd collapse(2) schedule(static,1)
    do j = 1, n
      do i = 1, n
        do k = 1, n
          c(i,j) = c(i,j) + a(i,k)*b(k,j)
        end do
      end do
    end do
  end subroutine
  subroutine transpose(a, b, n)
    integer :: n, i, j
    double precision :: a(n,n), b(n,n)
!$omp target teams distribute parallel do simd collapse(2)
    do j = 1, n
      do i = 1, n
        b(j,i) = b(j,i) + a(i,j)
        a(i,j) = a(i,j) + 1
      end do
    end do
  end subroutine
  subroutine star(a, b, w, n)
    integer :: n, i, j, ii, jj
    double precision :: a(n,n), b(n,n), w(-r:r,-r:r)
!$omp target teams distribute parallel do simd collapse(2)
    do j = r, n-r-1
      do i = r, n-r-1
        do jj = -r, r
          b(i+1,j+1) = b(i+1,j+1) + w(0,jj)*a(i+1,j+jj+1)
        end do
        do ii = -r, -1
          b(i+1,j+1) = b(i+1,j+1) + w(ii,0)*a(i+ii+1,j+1)
        end do
        do ii = 1, r
          b(i+1,j+1) = b(i+1,j+1) + w(ii,0)*a(i+ii+1,j+1)
        end do
      end do
    end do
  end subroutine
  subroutine grid(a, b, w, n)
    integer :: n, i, j, ii, jj
    double precision :: a(n,n), b(n,n), w(-r:r,-r:r)
!$omp target teams distribute parallel do simd collapse(2)
    do j = r, n-r-1
      do i = r, n-r-1
        do jj = -r, r
          do ii = -r, r
            b(i+1,j+1) = b(i+1,j+1) + w(ii,jj)*a(i+ii+1,j+jj+1)
          end do
        end do
      end do
    end do
  end subroutine
end program
