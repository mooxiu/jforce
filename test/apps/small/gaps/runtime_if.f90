! An if around the loops of a target region, whose condition is only known at
! run time (CloverLeaf, PdV and advec_mom)
program runtime_if
  implicit none
  double precision :: x(12), a(12)
  logical :: predict
  integer :: i, n
  x = [(i*1.5d0, i = 1, 12)]
  do n = 1, 2
    predict = n == 1
!$omp target map(to: x, predict) map(from: a)
    if (predict) then
!$omp parallel do
      do i = 1, 12
        a(i) = x(i) + 1
      end do
    else
!$omp parallel do
      do i = 1, 12
        a(i) = 2*x(i)
      end do
    end if
!$omp end target
    print '(6f10.3)', a
  end do
end program
