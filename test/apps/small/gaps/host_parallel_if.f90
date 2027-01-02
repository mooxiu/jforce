! With --jit-workdistribute flang also rejects a host `parallel do` with
! an if inside, although nothing of it runs on the device (TeaLeaf).
program host_parallel_if
  implicit none
  double precision :: a(12)
  integer :: i, t
  a = 0
!$omp parallel do private(i)
  do t = 1, 3
    if (t > 1) then
      do i = 4*t-3, 4*t
        a(i) = i
      end do
    end if
  end do
  print '(6f8.2)', a
end program
