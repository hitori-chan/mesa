/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include <gtest/gtest.h>

#ifndef _WIN32

#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

#include "util/os_time.h"
#include "util/u_atomic.h"
#include "util/u_queue.h"

#define SLOTS 4

/* The process's last handler, registered before any queue's: where the
 * destructors of an application's globals run
 */
static void (*at_last)(void);

static struct last {
   ~last()
   {
      if (at_last)
         at_last();
   }
} last;

static struct util_queue queue;
static struct util_queue_fence running, fences[SLOTS], late;
static bool started, release, cleaned[SLOTS];
static thrd_t producer;

static void
busy(void *job, void *global, int thread)
{
   p_atomic_set(&started, true);

   /* Until its queue ends, or the test lets it go */
   while (p_atomic_read(&queue.num_threads) && !p_atomic_read(&release))
      thrd_yield();
}

static void
nothing(void *job, void *global, int thread)
{
}

static void
clean(void *job, void *global, int thread)
{
   *(bool *)job = true;
}

/* One job running and every slot taken */
static void
fill(void)
{
   if (!util_queue_init(&queue, "test", SLOTS, 1, 0, NULL))
      _exit(2);

   util_queue_fence_init(&running);
   util_queue_add_job(&queue, &queue, &running, busy, NULL, 0);
   while (!p_atomic_read(&started))
      thrd_yield();

   for (unsigned i = 0; i < SLOTS; ++i) {
      util_queue_fence_init(&fences[i]);
      util_queue_add_job(&queue, &cleaned[i], &fences[i], nothing, clean, 0);
   }
}

static int
produce(void *data)
{
   util_queue_add_job(&queue, &queue, &late, nothing, NULL, 0);
   return 0;
}

static void
wait_all(void)
{
   int64_t until = os_time_get_nano() + 5000000000ll;
   int bad = 0;

   for (unsigned i = 0; i < SLOTS; ++i)
      bad += !util_queue_fence_wait_timeout(&fences[i], until);
   bad += !util_queue_fence_wait_timeout(&running, until);
   bad += !util_queue_fence_wait_timeout(&late, until);
   if (!bad)
      thrd_join(producer, NULL);
   _exit(bad ? 1 : 0);
}

/* A full queue's jobs are dropped by exit(), and nobody waits for them: not on
 * their fences, not for room in the queue.
 */
static void
exit_when_full(void)
{
   fill();

   util_queue_fence_init(&late);
   thrd_create(&producer, produce, NULL);

   /* It has reset its fence and sleeps, but for a moment on a busy machine:
    * then it finds the queue ended, which must do as well
    */
   while (util_queue_fence_is_signalled(&late))
      thrd_yield();
   os_time_sleep(20000);

   at_last = wait_all;
   exit(1);
}

/* A job is found in a full queue: dropped at once, not waited for */
static void
drop_when_full(void)
{
   fill();

   for (unsigned i = 0; i < SLOTS; ++i) {
      util_queue_drop_job(&queue, &fences[(i + 1) % SLOTS]);
      if (!cleaned[(i + 1) % SLOTS] ||
          !util_queue_fence_is_signalled(&fences[(i + 1) % SLOTS]))
         _exit(1);
   }

   p_atomic_set(&release, true);
   util_queue_fence_wait(&running);
   util_queue_destroy(&queue);
   _exit(0);
}

/* The status of a process of its own, SIGALRM's if it hangs */
static int
run(void (*test)(void))
{
   fflush(NULL);
   pid_t pid = fork();

   if (pid == 0) {
      alarm(20);
      test();
      _exit(3);
   }

   int status = -1;
   waitpid(pid, &status, 0);
   return status;
}

TEST(Queue, ExitWhenFull)
{
   EXPECT_EQ(run(exit_when_full), 0);
}

TEST(Queue, DropWhenFull)
{
   EXPECT_EQ(run(drop_when_full), 0);
}

#endif
