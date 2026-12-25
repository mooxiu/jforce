! Arrays whose lower bound is not 1
program lower_bound
  implicit none
  integer, parameter :: n = 8, m = 6
  double precision :: c(-1:n+2,0:m+1), o(-1:n+2,0:m+1)
  double precision, allocatable :: a(:,:), b(:,:)
  integer :: i, j, x0, x1, y0, y1
  do j = 0, m+1
    do i = -1, n+2
      c(i,j) = i*i + 3.d0*j
    end do
  end do
  o = 0
!$omp target teams distribute parallel do collapse(2)
  do j = 1, m
    do i = 1, n
      o(i,j) = c(i-2,j) + c(i+2,j) - c(i,j-1)*c(i,j+1)
    end do
  end do
  print '(6f12.4)', o
  o = 0
  call constant_bounds(c, o, n, m)
  print '(6f12.4)', o
  x0 = 1; x1 = 7; y0 = 1; y1 = 5
  allocate(a(x0-2:x1+2,y0-2:y1+2), b(x0-2:x1+3,y0-2:y1+2))
  do j = y0-2, y1+2
    do i = x0-2, x1+2
      a(i,j) = i + 0.1d0*j
    end do
  end do
  b = 0
  call variable_bounds(x0, x1, y0, y1, a, b)
  print '(6f12.4)', b
contains
  subroutine constant_bounds(a, b, n, m)
    integer :: n, m, i, j
    double precision :: a(-1:n+2,0:m+1), b(-1:n+2,0:m+1)
!$omp target teams distribute parallel do collapse(2)
    do j = 1, m
      do i = 1, n
        b(i,j) = a(i-2,j) + a(i+2,j) + a(i,j-1)*a(i,j+1)
      end do
    end do
  end subroutine
  subroutine variable_bounds(x0, x1, y0, y1, a, b)
    integer :: x0, x1, y0, y1, i, j
    double precision :: a(x0-2:x1+2,y0-2:y1+2), b(x0-2:x1+3,y0-2:y1+2)
!$omp target teams distribute parallel do
    do j = y0, y1
      do i = x0, x1+1
        b(i,j) = a(i-1,j) + 2*a(i,j) + a(i,j-1)
      end do
    end do
  end subroutine
end program
