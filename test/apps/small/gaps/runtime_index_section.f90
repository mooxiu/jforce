! An array expression with an index that is only known at run time (NEMO)
program runtime_index_section
  implicit none
  double precision :: a(6,4)
  a = 1
  call clear(a, 4)
  print '(6f8.2)', a
contains
  subroutine clear(x, k)
    integer :: k
    double precision :: x(6,4)
!$omp target teams workdistribute
    x(:,k) = 0
!$omp end target teams workdistribute
  end subroutine
end program
