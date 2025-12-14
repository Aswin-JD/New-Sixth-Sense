package com.sdk.glassessdksample.ui
import android.view.View

/**
 * @Author: Hzy
 * @CreateDate: 2021/6/25 14:14
 * <p>
 * "Programs should be written for people to read,
 * and only incidentally for machines to execute"
 *
 */
/**
 * Batch set click events for views.
 *
 * @param v The views to click
 * @param block The callback code block for handling click events
 */
fun setOnClickListener(vararg v: View?, block: View.() -> Unit) {
    val listener = View.OnClickListener { it.block() }
    v.forEach { it?.setOnClickListener(listener) }
}


