! A private array: flang supports only private scalars (PRK, transpose).
program private_array
  implicit none
  double precision :: a(3,8), t(3)
  integer :: i, k
!$omp target teams distribute parallel do private(t,k)
  do i = 1, 8
    do k = 1, 3
      t(k) = i*k
    end do
    a(1,i) = t(1) + t(2)
    a(2,i) = t(2) + t(3)
    a(3,i) = t(1)*t(3)
  end do
  print '(3f8.2)', a
end program
