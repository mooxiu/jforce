! Stores under an if
program masked_store
  implicit none
  integer, parameter :: n = 6, m = 5, l = 4
  double precision :: v(n,m), r(n,m), a(n,m,l), x(n,m,l), y(2*n)
  integer :: i, j, k
  do j = 1, m
    do i = 1, n
      v(i,j) = i + 10*j; r(i,j) = i*j
      do k = 1, l
        x(i,j,k) = sin(1.d0*i + 7*j + 50*k)
      end do
    end do
  end do
!$omp target teams distribute parallel do collapse(2)
  do j = 1, m
    do i = 1, n
      if (i == 3 .and. j == 2) v(i,j) = v(i,j) + r(i,j)
    end do
  end do
  print '(6f12.6)', v
!$omp target teams distribute parallel do collapse(2)
  do j = 1, m
    do i = 1, n
      if (i >= 3) then
        v(i,j) = 2*r(i,j)
      else
        v(i,j) = -1
      end if
    end do
  end do
  print '(6f12.6)', v
  a = 3
!$omp target teams distribute parallel do collapse(3)
  do k = 1, l
    do j = 1, m
      do i = 1, n
        if (x(i,j,k) > 0 .and. k > 2) then
          a(i,j,k) = x(i,j,k)
        else if (j == 3) then
          a(i,j,k) = -x(i,j,k)
        end if
      end do
    end do
  end do
  print '(6f12.6)', a
  y = 0
!$omp target teams distribute parallel do
  do i = 1, n
    if (x(i,1,1) > 0) y(2*i) = i
  end do
  print '(6f12.6)', y
  call runtime_index(a, 4)
  print '(6f12.6)', a
contains
  ! nz is not known when the kernel is raised.
  subroutine runtime_index(s, nz)
    double precision :: s(n,m,l)
    integer :: nz, i, k
!$omp target teams distribute parallel do collapse(2)
    do k = 1, l
      do i = 1, n
        if (k == 3) then
          s(i,nz+1,k) = 0
        else
          s(i,nz+1,k) = s(i,nz,k)
        end if
      end do
    end do
  end subroutine
end program
